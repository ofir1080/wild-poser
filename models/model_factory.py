from . import MODELS


def get_model(model_args, data_args):
    model_name = model_args.model_name
    model_class = MODELS[model_name]
    return model_class(model_args=model_args, data_args=data_args)
