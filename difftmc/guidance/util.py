from difftmc.guidance.base import Guidance


AVAIL_GUIDANCE = {}

def register(cls=None, *, name=None):
    """A decorator for registering model classes."""

    def _register(cls):
        if name is None:
            local_name = cls.__name__
        else:
            local_name = name
        if local_name in AVAIL_GUIDANCE:
            raise ValueError(f'Already registered model with name: {local_name}')
        AVAIL_GUIDANCE[local_name] = cls
        return cls

    if cls is None:
        return _register
    else:
        return _register(cls)


def get_guidance(name, **kwargs) -> 'Guidance':
    if name not in AVAIL_GUIDANCE:
        raise KeyError(f'Allowed guidance: {list(AVAIL_GUIDANCE.keys())}')
    return AVAIL_GUIDANCE[name](**kwargs)