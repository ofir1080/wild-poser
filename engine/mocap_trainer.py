from transformers import Trainer
from transformers.trainer_pt_utils import get_parameter_names
from transformers.training_args import ParallelMode
from transformers.trainer import _is_peft_model, is_torch_xla_available, is_torch_npu_available, is_torch_mlu_available, MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
from transformers.utils import logging
from typing import Dict
import torch
import wandb
import numpy as np
import random
import os

logger = logging.get_logger(__name__)


class MoCapTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _maybe_log_save_evaluate(self, tr_loss, grad_norm, model, trial, epoch, ignore_keys_for_eval):
        if self.control.should_log and self.state.global_step > self._globalstep_last_logged:
            logs: Dict[str, float] = {}

            # all_gather + mean() to get average loss over all processes
            tr_loss_scalar = self._nested_gather(tr_loss).mean().item()

            # reset tr_loss to zero
            tr_loss -= tr_loss

            logs["loss"] = round(tr_loss_scalar / (self.state.global_step - self._globalstep_last_logged), 4)
            logs["learning_rate"] = self._get_learning_rate()
            logs["step"] = self.state.global_step

            self._total_loss_scalar += tr_loss_scalar
            self._globalstep_last_logged = self.state.global_step
            self.store_flos()
            self.log(logs)

        metrics = None
        if self.control.should_evaluate:
            metrics = self.evaluate(ignore_keys=ignore_keys_for_eval)
            self._report_to_hp_search(trial, self.state.global_step, metrics)

            # Run delayed LR scheduler now that metrics are populated
            if isinstance(self.lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                metric_to_check = self.args.metric_for_best_model
                if not metric_to_check.startswith("eval_"):
                    metric_to_check = f"eval_{metric_to_check}"
                self.lr_scheduler.step(metrics[metric_to_check])

        if self.control.should_save:
            self._save_checkpoint(model, trial, metrics=metrics)
            self.control = self.callback_handler.on_save(self.args, self.state, self.control)
            
    def log(self, logs: Dict[str, float]) -> None:
        """
        Log `logs` on the various objects watching training.

        Subclass and override this method to inject custom behavior.

        Args:
            logs (`Dict[str, float]`):
                The values to log.
        """
        if self.state.epoch is not None:
            logs["epoch"] = self.state.epoch
        if self.args.include_num_input_tokens_seen:
            logs["num_input_tokens_seen"] = self.state.num_input_tokens_seen

        output = {**logs, **{"step": self.state.global_step}}
        self.state.log_history.append(output)
        if wandb.run is not None and self.control.should_log:
            wandb.log(logs, step=self.state.global_step)
        self.control = self.callback_handler.on_log(self.args, self.state, self.control, logs)

    def compute_loss(self, model, inputs, return_outputs=False):
        """
        How the loss is computed by Trainer. By default, all models return the loss in the first element.

        Subclass and override for custom behavior.
        """
        if self.label_smoother is not None and "labels" in inputs:
            labels = inputs.pop("labels")
        else:
            labels = None
        outputs = model(**inputs)
        # Save past state if it exists
        # TODO: this needs to be fixed and made cleaner later.
        if self.args.past_index >= 0:
            self._past = outputs[self.args.past_index]

        if labels is not None:
            unwrapped_model = self.accelerator.unwrap_model(model)
            if _is_peft_model(unwrapped_model):
                model_name = unwrapped_model.base_model.model._get_name()
            else:
                model_name = unwrapped_model._get_name()
            if model_name in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.values():
                loss = self.label_smoother(outputs, labels, shift_labels=True)
            else:
                loss = self.label_smoother(outputs, labels)
        else:
            if isinstance(outputs, dict) and "loss" not in outputs:
                raise ValueError(
                    "The model did not return a loss from the inputs, only the following keys: "
                    f"{','.join(outputs.keys())}. For reference, the inputs it received are {','.join(inputs.keys())}."
                )
            # We don't use .loss here since the model may return tuples instead of ModelOutput.
            if isinstance(outputs, dict):
                loss = outputs["loss"]
                if isinstance(loss, dict) and self.state.global_step == self._globalstep_last_logged:
                    loss_dict = loss.copy()
                    logs = {}
                    for k,v in loss_dict.items():
                        if k.startswith("loss_") or k.endswith('_err'):
                            logs.update({k: v.item()})
                    self.log(logs)
            else:
                loss = outputs[0]
            if isinstance(loss, dict):
                loss = loss["loss"] 

        # Log additional losses
        # if isinstance(outputs["loss"], dict) and wandb.run is not None:
        #     loss_dict = outputs["loss"].copy()
        #     for key, value in loss_dict.items():
        #         if key.startswith("loss_"):
        #             wandb.log({key: value.item()})

        return (loss, outputs) if return_outputs else loss


    def __create_optimizer(self):
        from torch.optim import AdamW
        print("Creating optimizer with param groups!")
        def create_optimizer(model, encoder_lr):
            encoder_params = [(n,p) for n,p in model.encoder.named_parameters() if p.requires_grad]
            encoder_decay_params_names = self.get_decay_parameter_names(model.encoder)

            other_params = [(n,p) for n, p in model.named_parameters() if not any(en in n for en in ['encoder']) and p.requires_grad]
            other_decay_params_names = [el for el in self.get_decay_parameter_names(model) if el not in encoder_decay_params_names]

            param_groups = [
                {"params": [p for n,p in encoder_params if n not in encoder_decay_params_names and p.requires_grad],
                 "lr": encoder_lr,
                 "weight_decay": 0.0},
                {"params": [p for n,p in encoder_params if n in encoder_decay_params_names and p.requires_grad],
                 "lr": encoder_lr,
                 "weight_decay": self.args.weight_decay},

                {"params": [p for n,p in other_params if n not in other_decay_params_names and p.requires_grad],
                 "lr": self.args.learning_rate,
                 "weight_decay": 0.0},
                {"params": [p for n,p in other_params if n in other_decay_params_names and p.requires_grad],
                 "lr": self.args.learning_rate,
                 "weight_decay": self.args.weight_decay},
                ]
            return AdamW(param_groups)

        self.optimizer = create_optimizer(self.model, encoder_lr=5e-5)


    def _load_rng_state(self, checkpoint):
        # Load RNG states from `checkpoint`
        if checkpoint is None:
            return

        if self.args.world_size > 1:
            process_index = self.args.process_index
            rng_file = os.path.join(checkpoint, f"rng_state_{process_index}.pth")
            if not os.path.isfile(rng_file):
                logger.info(
                    f"Didn't find an RNG file for process {process_index}, if you are resuming a training that "
                    "wasn't launched in a distributed fashion, reproducibility is not guaranteed."
                )
                return
        else:
            rng_file = os.path.join(checkpoint, "rng_state.pth")
            if not os.path.isfile(rng_file):
                logger.info(
                    "Didn't find an RNG file, if you are resuming a training that was launched in a distributed "
                    "fashion, reproducibility is not guaranteed."
                )
                return

        checkpoint_rng_state = torch.load(rng_file)
        random.setstate(checkpoint_rng_state["python"])
        np.random.set_state(checkpoint_rng_state["numpy"])
        torch.random.set_rng_state(checkpoint_rng_state["cpu"])
        if torch.cuda.is_available():
            if self.args.parallel_mode == ParallelMode.DISTRIBUTED:
                torch.cuda.random.set_rng_state_all(checkpoint_rng_state["cuda"][:torch.cuda.device_count()])
            else:
                try:
                    torch.cuda.random.set_rng_state(checkpoint_rng_state["cuda"])
                except Exception as e:
                    logger.info(
                        f"Didn't manage to set back the RNG states of the GPU because of the following error:\n {e}"
                        "\nThis won't yield the same results as if the training had not been interrupted."
                    )
        if is_torch_xla_available():
            xm.set_rng_state(checkpoint_rng_state["xla"])
        if is_torch_npu_available():
            if self.args.parallel_mode == ParallelMode.DISTRIBUTED:
                torch.npu.random.set_rng_state_all(checkpoint_rng_state["npu"])
            else:
                try:
                    torch.npu.random.set_rng_state(checkpoint_rng_state["npu"])
                except Exception as e:
                    logger.info(
                        f"Didn't manage to set back the RNG states of the NPU because of the following error:\n {e}"
                        "\nThis won't yield the same results as if the training had not been interrupted."
                    )
        if is_torch_mlu_available():
            if self.args.parallel_mode == ParallelMode.DISTRIBUTED:
                torch.mlu.random.set_rng_state_all(checkpoint_rng_state["mlu"])
            else:
                try:
                    torch.mlu.random.set_rng_state(checkpoint_rng_state["mlu"])
                except Exception as e:
                    logger.info(
                        f"Didn't manage to set back the RNG states of the MLU because of the following error:\n {e}"
                        "\nThis won't yield the same results as if the training had not been interrupted."
                    )

