import torch
import torch.nn as nn
# from transformers import T5ForConditionalGeneration, T5Config
from .modeling_t5 import T5ForConditionalGeneration
from transformers import T5Config
from ..losses import LOSSES
from ..noise_modeling import *
from ..utils import load_model_from_safetensors
from tqdm import tqdm
from transformers.configuration_utils import logger
from models.noise_modeling import _add_noise_v1
import logging

logger.setLevel(logging.WARN)


def half_gaussian_1d_filter(p, kernel_size=11):
    if p.shape[0] == 1:
        return p
    if kernel_size % 2 == 0:
        raise ValueError("Kernel size must be odd.")
    sigma = kernel_size // 4 + 1
    h_kernel = kernel_size // 2 + 1
    x = torch.arange(kernel_size, dtype=p.dtype, device=p.device) - kernel_size // 2
    gaussian_k = torch.exp(-(x**2) / (2 * sigma**2))[:h_kernel]
    gaussian_k = gaussian_k[:h_kernel]
    gaussian_k = gaussian_k[-min(h_kernel, p.shape[0]):]
    kernel = gaussian_k / gaussian_k.sum()
    kernel = kernel.view(-1, 1, 1)
    return (p[-h_kernel:] * kernel).sum(0)[None]


class PWDEmbed(nn.Module):
    def __init__(self, d_model, d_io):
        super(PWDEmbed, self).__init__()
        assert d_model % d_io == 0
        self.conv = nn.Conv2d(1, out_channels=d_model // d_io, kernel_size=(d_io, 1), bias=False)
    
    def forward(self, x):
        B, T, J, J = x.shape
        x = x.reshape(B*T, 1, J, J)
        x = self.conv(x)
        return x.reshape(B, T, -1)


class PoseEmbed(nn.Module):
    def __init__(self, num_joints, d_model, d_io):
        super(PoseEmbed, self).__init__()
        # max_seq_length = 16
        self.s_pose_embed = nn.Linear(d_io, d_model // d_model)
        self.s_pos_embed = nn.Parameter(torch.randn(1, 1, num_joints, d_model // 8))
        self.t_pose_embed = nn.Linear(d_model // 8 * num_joints, d_model)
        # self.t_pos_embed = nn.Parameter(torch.randn(1, max_seq_length, d_model))

    def forward(self, x):
        B, T, J, _ = x.shape
        x_pose_embed = self.s_pose_embed(x) # B, T, J, d_model // 8
        x_pose_embed = x_pose_embed + self.s_pos_embed
        x_pose_embed = x_pose_embed.view(B, T, -1)  # B, T, J*d_model // 8
        x_pose_embed = self.t_pose_embed(x_pose_embed)  # B, T, d_model
        return x_pose_embed.view(B, T, -1)  # B, T, J*d_model


class T5ForMocap(nn.Module):
    def __init__(self, model_args, data_args):
        super(T5ForMocap, self).__init__()
        self.model_name = model_args.model_name
        if model_args.loss.type != 'none':
            self.loss_fn = LOSSES[model_args.loss.type](**model_args.loss.kwargs)
        else:
            self.loss_fn = None
        self.calc_loss = self.loss_fn is not None
        self.model_args = model_args[model_args.model_name]
        self.data_args = data_args[data_args.dataset_name]
        self.seq_length = self.data_args.seq_length

        self.d_io = 3 # for x y and z coords
        self.num_joints = self.data_args.num_joints + len(getattr(self.data_args, 'refs', []))

        # Encoder
        self.encoder_args = self.model_args.encoder[self.model_args.encoder.model_name]
        self.encoder_num_joints = self.encoder_args.num_joints + len(getattr(self.data_args, 'refs', []))
        if self.model_args.encoder.model_name == 'projector':
            self.encoder = nn.Sequential(
                nn.Flatten(-2, -1),
                nn.Linear(self.encoder_num_joints**2, self.encoder_args.dim_feat * self.num_joints),
            )
            self.matcher = nn.Identity()
        else:
            self.encoder = self.get_encoder(self.model_args.encoder, data_args)
            if self.model_args.encoder.freeze:
                from ..utils import freeze_module
                freeze_module(self.encoder)
            self.matcher = nn.Linear(self.encoder.dim_feat, self.encoder.dim_feat)
        
        # Decoder
        HF_model_name = self.model_args.HF_model_name
        self.config = T5Config.from_pretrained(HF_model_name)
        self.config.d_model = self.encoder_args.dim_feat * self.num_joints

        self.config.gated_ca = getattr(self.model_args, 'gated_ca', False)
        self.config.inter_attention = getattr(self.model_args, 'inter_attention', False)
        if self.config.inter_attention:
            self.config.inat_d_model = self.config.d_model // self.num_joints

        model = T5ForConditionalGeneration(config=self.config)
        self.decoder = model.get_decoder()
        self.decoder.apply(model._init_weights)
        del model
        del self.decoder.embed_tokens

        self.pose_embed = PoseEmbed(self.num_joints, self.config.d_model, self.d_io)

        self.head = nn.Linear(self.config.d_model, (self.num_joints)*self.d_io)
        if getattr(self.model_args, 'denoise_prompts', None):
            self.denoise_prompts = nn.Parameter(torch.randn(self.seq_length, self.config.d_model))

        self.start_token_emed = nn.Parameter(torch.randn(1, self.config.d_model))
        if self.model_args.encoder.mask_type == 'diag':
            self.enc_attn_mask = torch.eye(self.seq_length, self.seq_length).unsqueeze(0)
        elif self.model_args.encoder.mask_type == 'causal':
            self.enc_attn_mask = torch.tril(torch.ones(self.seq_length, self.seq_length)).unsqueeze(0)

        # decoder forward type
        if getattr(self.model_args, 'ff_type', 'teacher_forcing') == 'free_running':
            self.ff_type = 'fr'
            self.forward_decoder = self.forward_decoder_free_running
        elif getattr(self.model_args, 'ff_type', 'teacher_forcing') == 'teacher_forcing':
            self.ff_type = 'tf'

        self.alternate_encoder = getattr(self.model_args, 'alternate_encoder', None)

        self.align_module = getattr(self.model_args, 'align_module', False)
        if self.align_module:
            self.align_head = nn.Linear(3, 3)
        
    def forward(self, x, labels=None, orients=None, attention_mask=None):
        B, T, J, J = x.shape
        
        if self.d_io == 3:
            y = labels['target_pos']
        elif self.d_io == 8:
            y = labels['target_dquats']
        elif self.d_io == self.num_joints:
            # for distance mocap
            y = labels['target_pwd']

        x_enc = x.flatten(0, 1) # B*T, J, J
        # with torch.no_grad():
        x_enc = self.encoder(x_enc, labels) # -> B*T, d
        if isinstance(x_enc, dict):
            x_enc, enc_loss = x_enc['repr'], x_enc['loss']
        else:
            enc_loss = None

        context = self.matcher(x_enc).reshape(B, T, -1) # -> B, T, d

        if self.ff_type == 'tf':
            y_embed = self.pose_embed(y)
            x_dec_input = self._shift_right(y_embed)
        else:
            x_dec_input = None
        if self.alternate_encoder is not None:
            enc_attn_mask = self.enc_attn_mask.expand(B, T, T)
            alt_mask = torch.rand((B, T, 1)) > self.alternate_encoder
            enc_attn_mask = enc_attn_mask * alt_mask
            x_dec = self.forward_decoder(x_dec_input, context, encoder_attention_mask=enc_attn_mask.to(context.device))
        else:
            x_dec = self.forward_decoder(x_dec_input, context, encoder_attention_mask=self.enc_attn_mask.to(context.device))

        preds = self.head(x_dec).view(B, T, -1, self.d_io)

        out = {'preds': preds}
        if self.calc_loss:
            loss = self.compute_loss(preds, labels)
            if enc_loss is not None:
                loss['loss'] += .5 * enc_loss['loss']
                for k, v in enc_loss.items():
                    loss[f'{k}_enc'] = v
            out['loss'] = loss
        return out

    def forward_decoder(self, x_dec_input, context, encoder_attention_mask, attention_mask=None):
        x_dec = self.decoder(inputs_embeds=x_dec_input,
                     encoder_hidden_states=context,
                     encoder_attention_mask=encoder_attention_mask,
                     attention_mask=attention_mask).last_hidden_state # -> B, T, d
        return x_dec

    def forward_decoder_free_running(self, x_dec_input, context, encoder_attention_mask):
        x_dec = self.start_token_emed.expand(context.shape[0], 1, -1)
        for i in range(self.seq_length):
            # sequencially forward pass through decoder
            out = self.decoder(inputs_embeds=x_dec[:, -self.seq_length:],
                        encoder_hidden_states=context,
                        encoder_attention_mask=encoder_attention_mask[:, i],
                        attention_mask=None).last_hidden_state # -> B, T, d

            x_dec = torch.cat([x_dec, out[:, -1:]], dim=1)
        return x_dec[:, 1:]

    def _shift_right(self, embeds):
        B, T, D = embeds.shape
        shifted_embeds = embeds.new_zeros(B, T, D)
        shifted_embeds[:, 1:] = embeds[:, :-1].clone()
        # shifted_embeds[:, 0] = embeds[:, 0].clone()
        shifted_embeds[:, 0] = self.start_token_emed
        return shifted_embeds

    def compute_loss(self, x, labels):
        if isinstance(labels, dict):
            labels = labels['target_pos']
        return self.loss_fn(x, labels)
 
    def get_encoder(self, model_args, data_args):
        from .. import MODELS
        from ..utils import load_model_from_safetensors
        model_cls = MODELS[model_args.model_name]
        enc_model =  model_cls(model_args, data_args)
        pt_ckpt_path = getattr(model_args[model_args.model_name], 'load_pretrained', None)
        if pt_ckpt_path is not None:
            enc_model = load_model_from_safetensors(enc_model, pt_ckpt_path)
        if model_args.freeze:
            from ..utils import freeze_module
            freeze_module(enc_model)
        return enc_model
    
    @torch.no_grad
    def generate(self, x, y=None, init_pose=None):
        B, T, J, D = x.shape
        max_length = T
        self.encoder.calc_loss = False

        if self.model_args.encoder.mask_type == 'diag':
            enc_attn_mask = torch.eye(self.seq_length, self.seq_length).unsqueeze(0)
        elif self.model_args.encoder.mask_type == 'causal':
            enc_attn_mask = torch.tril(torch.ones(T, T)).unsqueeze(0)
        enc_attn_mask = enc_attn_mask.to(x.device)

        # Encode input
        x_enc = x.flatten(0, 1) # B*T, J, J
        x_enc = self.encoder(x_enc) # -> B, T, d
        if isinstance(x_enc, dict):
            x_enc = x_enc['repr']

            context = self.matcher(x_enc).reshape(B, T, -1) # -> B, T, J, d
            decoder_input = self.start_token_emed.expand(B, 1, -1)
            # decoder_input = self.pose_embed(y[:, :1])

        if init_pose is not None:
            decoder_input = torch.cat([decoder_input, self.pose_embed(init_pose)], 1)
            generated_sequence = [p[None, None, ...] for p in init_pose[0]]
            s_idx = init_pose.shape[1]
        else:            
            generated_sequence = []
            s_idx = 0

        with tqdm(total=max_length) as pbar:
            for i in range(s_idx, max_length, self.seq_length):
                seq_len = max_length % self.seq_length if i + self.seq_length > max_length else self.seq_length
                for j in range(seq_len):
                    decoder_output = self.forward_decoder(x_dec_input=decoder_input[:, -self.seq_length:].cuda(),
                                                        context=context[:, i:i+seq_len],
                                                        encoder_attention_mask=enc_attn_mask[:, j, :seq_len])
                    # decoder_input = torch.cat([decoder_input, decoder_output[:, -1:]], dim=1)
                    next_pose = self.head(decoder_output[:, -1:]).view(B, 1, self.num_joints, self.d_io)
                    decoder_input = torch.cat([decoder_input.cpu(), self.pose_embed(next_pose).cpu()], dim=1)
                    generated_sequence.append(next_pose)
                    pbar.update(1)
            
        generated_sequence = torch.cat(generated_sequence, dim=1)
        loss = self.compute_loss(generated_sequence, y) if y is not None else None        
        return generated_sequence.squeeze(0), loss


class WiP(T5ForMocap):
    def __init__(self, model_args, data_args):
        super(WiP, self).__init__(model_args, data_args)
        self.aux_pwd = getattr(model_args.loss, 'aux_pwd', True)
        try:
            self.pwd_loss_fn = LOSSES['pwd_loss'](recon_term=1., rigidity_term=model_args.loss.kwargs.rigidity_term, tri_term=.0, key_suffix='_head')
        except:
            self.pwd_loss_fn = LOSSES['pwd_loss'](recon_term=1., rigidity_term_v2=model_args.loss.kwargs.rigidity_term_v2, tri_term=.0, key_suffix='_head')

        if getattr(model_args.loss, 'consistency', 0) > 0:
            self.cons_loss_fn = LOSSES['consistency_loss'](alpha=model_args.loss.consistency)
        if getattr(self.model_args, 'noise_fn', None) is not None:
            self.noise_fn = NOISE_FNS[self.model_args.noise_fn.name]
            self.n_params = self.model_args.noise_fn.kwargs
        self.j_in = self.encoder_num_joints # (^2...)
        self.j_out = self.num_joints # (^2...)
        self.pose_embed = PWDEmbed(self.config.d_model, self.j_out)
        self.pwd_head = nn.Linear(self.config.d_model, self.j_out**2)
        self.proj_head = nn.Linear(self.config.d_model, self.j_out*3)
        del self.head # (from parent..)

        if hasattr(self.model_args, 'pt_ckpt'):
            load_model_from_safetensors(self, self.model_args.pt_ckpt)

        if hasattr(self.model_args, 'ft_only'):
            assert hasattr(self.model_args, 'pt_ckpt')
            m_names = self.model_args.ft_only
            logger.warning(f"Training only params that contain *{m_names}*:")
            for n, p in self.named_parameters():
                is_train = bool(sum(nf in n for nf in m_names))
                if not is_train:
                    p.requires_grad = False
                    # logger.warning(f'\t{n}')
                else:
                    logger.warning(f'\t{n}')
        

    def forward(self, x, labels=None, orients=None, attention_mask=None):
        B, T, J, J = x.shape

        y = labels['target_pwd']

        x_enc = x.flatten(0, 1) # B*T, J, J
        if hasattr(self, 'noise_fn'):
            x_enc = self.noise_fn(x_enc, **self.n_params)
        if isinstance(self.encoder, nn.Sequential):
            x_enc = self.encoder(x_enc) # -> B*T, d
        else:
            x_enc = self.encoder(x_enc, labels) # -> B*T, d
        if isinstance(x_enc, dict):
            x_enc, enc_loss = x_enc['repr'], x_enc['loss']
        else:
            enc_loss = None

        context = self.matcher(x_enc).reshape(B, T, -1) # -> B, T, d

        y_embed = self.pose_embed(y)
        x_dec_input = self._shift_right(y_embed)
        x_dec = self.forward_decoder(x_dec_input, context, encoder_attention_mask=self.enc_attn_mask.to(context.device))

        preds_pwd = self.pwd_head(x_dec).view(B, T, self.j_out, self.j_out)
        preds_pos = self.proj_head(x_dec).view(B, T, self.j_out, 3)
        preds = {'pwd': preds_pwd, 'pos': preds_pos}

        out = {'preds': preds_pos, 'preds_pwd': preds_pwd}
        if self.calc_loss:
            loss = self.compute_loss(preds, labels)
            if enc_loss is not None:
                loss['loss'] += .5 * enc_loss['loss']
                for k, v in enc_loss.items():
                    loss[f'{k}_enc'] = v
            out['loss'] = loss
        return out

    def compute_loss(self, preds, labels):
        loss_dict = self.loss_fn(preds['pos'], labels['target_pos'])
        loss_dict_head = self.pwd_loss_fn(preds['pwd'], labels['target_pwd'])
        loss_dict.update(loss_dict_head)
        if hasattr(self, 'cons_loss_fn'):
            cons_loss = self.cons_loss_fn(x_pwd=preds['pwd'], x_pos=preds['pos'])
            loss_dict['loss_consistency'] = cons_loss
            loss_dict['loss'] += cons_loss
        loss_dict['loss'] += (loss_dict_head[f'loss{self.pwd_loss_fn.key_suffix}'] * float(self.aux_pwd))
        return loss_dict

    def compute_metrics(self, preds, labels):
        return self.compute_loss({'pos': preds[0], 'pwd': preds[1]}, labels)
    
    @torch.no_grad
    def generate(self, x, y=None, init_pose=None, add_noise=False, noise_params=None):
        B, T, J, D = x.shape
        max_length = T
        self.encoder.calc_loss = False

        if self.model_args.encoder.mask_type == 'diag':
            enc_attn_mask = torch.eye(self.seq_length, self.seq_length).unsqueeze(0)
        elif self.model_args.encoder.mask_type == 'causal':
            enc_attn_mask = torch.tril(torch.ones(T, T)).unsqueeze(0)
        enc_attn_mask = enc_attn_mask.to(x.device)
        dec_attn_mask = torch.ones(self.seq_length, self.seq_length).unsqueeze(0).to(x.device)

        # Encode input
        x_enc = x.flatten(0, 1) # B*T, J, J
        if add_noise:
            if not hasattr(self, 'noise_fn'):
                logger.warning(f"No noise fn found, setting default noise_fn")
                self.noise_fn = _add_noise_v1
                if not noise_params:
                    self.n_params = noise_params
                # return
            else:
                if noise_params is not None:
                    self.n_params = noise_params
                logger.warning(f"noise function: {self.noise_fn} with params: {self.n_params}")
                x_enc = self.noise_fn(x_enc, **self.n_params)

        x_enc = self.encoder(x_enc) # -> B, T, d
        if isinstance(x_enc, dict):
            x_enc = x_enc['repr']

        context = self.matcher(x_enc).reshape(B, T, -1) # -> B, T, J, d
        decoder_input = self.start_token_emed.expand(B, 1, -1)
        # decoder_input = self.pose_embed(y[:, :1])
            
        if init_pose is not None:
            decoder_input = torch.cat([decoder_input, self.pose_embed(init_pose)], 1)
            generated_sequence = [p[None, None, ...] for p in init_pose[0]]
            s_idx = init_pose.shape[1]
        else:
            generated_sequence = []
            generated_pwd_sequence = []
            s_idx = 0

        with tqdm(total=max_length) as pbar:
            # Generate sequence
            for i in range(s_idx, max_length, self.seq_length):
                seq_len = max_length % self.seq_length if i + self.seq_length > max_length else self.seq_length
                for j in range(seq_len):
                    # Forward pass through decoder
                    decoder_output = self.forward_decoder(x_dec_input=decoder_input[:, -self.seq_length:].cuda(),
                                                        context=context[:, i:i+seq_len],
                                                        encoder_attention_mask=enc_attn_mask[:, j, :seq_len],
                                                        attention_mask=dec_attn_mask[:, j, :i+1])
                    next_pwd = self.pwd_head(decoder_output[:, -1:]).view(B, 1, self.num_joints, self.num_joints)
                    next_pose = self.proj_head(decoder_output[:, -1:]).view(B, 1, self.num_joints, 3)

                    decoder_input = torch.cat([decoder_input.cpu(), self.pose_embed(next_pwd).cpu()], dim=1)
                    generated_pwd_sequence.append(next_pwd)
                    generated_sequence.append(next_pose)
                    pbar.update(1)
            
        generated_sequence = torch.cat(generated_sequence, dim=1)
        generated_pwd_sequence = torch.cat(generated_pwd_sequence, dim=1)
        loss = self.compute_loss({'pos': generated_sequence, 'pwd': generated_pwd_sequence}, y) if y is not None else None        
        return generated_sequence.squeeze(0), loss, generated_pwd_sequence
