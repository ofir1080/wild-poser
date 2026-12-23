# import torch
# from safetensors.torch import load_file
# from transformers.utils import logging

# logging.set_verbosity_info()
# logger = logging.get_logger(__name__)


# def load_model_from_safetensors(model, safetensors_path):
#     if not safetensors_path.endswith('model.safetensors'):
#         safetensors_path = safetensors_path + '/model.safetensors'
#     loaded_state_dict = load_file(safetensors_path)
#     model_state_dict = model.state_dict()
#     new_state_dict = {}

#     for name, param in loaded_state_dict.items():
#         if name in model_state_dict:
#             if param.shape == model_state_dict[name].shape:
#                 new_state_dict[name] = param
#             else:
#                 logger.warn(f"Warning: Size mismatch for {name}. Expected {model_state_dict[name].shape}, got {param.shape}. Skipping.")
#         else:
#             logger.warn(f"Warning: {name} not found in model architecture. Skipping.")

#     model.load_state_dict(new_state_dict, strict=False)

#     missing_keys = set(model_state_dict.keys()) - set(new_state_dict.keys())
#     if missing_keys:
#         logger.warn("Warning: The following keys were not found in the loaded state dict:")
#         for key in missing_keys:
#             logger.warn(f"  - {key}")

#     logger.warn(f"Model {model.__module__} loaded successfully with warnings for mismatched or missing weights.")
#     return model

