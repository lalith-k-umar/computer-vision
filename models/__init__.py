def create_model(args, logger=None):
    model = None

    if args.model_type == 'bi-causal':
        from models.BiCausal_strategy1 import bicausal
        model = bicausal(args)
    elif args.model_type == 'bi-causal-unified':
        from models.BiCausal_unified import bicausal_unified
        model = bicausal_unified(args)
    else:
        raise ValueError("Model {} not recognized.".format(
            args.model_type))

    if logger:
        logger.info("--> model {} was created".format(
            args.model_type))

    return model
