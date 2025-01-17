import typing

if typing.TYPE_CHECKING:
    from difftmc.context.base import ContextModel


AVAIL_CONTEXT = {}


def register(cls=None, *, name=None):
    """A decorator for registering model classes."""

    def _register(cls):
        if name is None:
            local_name = cls.__name__
        else:
            local_name = name
        if local_name in AVAIL_CONTEXT:
            raise ValueError(f'Already registered model with name: {local_name}')
        AVAIL_CONTEXT[local_name] = cls
        return cls

    if cls is None:
        return _register
    else:
        return _register(cls)


def get_context_model(name, **kwargs) -> 'ContextModel':
    if name not in AVAIL_CONTEXT:
        raise KeyError(f'Allowed models: {list(AVAIL_CONTEXT.keys())}')
    return AVAIL_CONTEXT[name](**kwargs)