from dimo.context.base import ContextModel
from dimo.context.util import register


@register(name='none')
class NoneContextModel(ContextModel):
    def __init__(self, **kwargs):
        pass
    
    def forward(self, *args, **kwargs):
        return None
    
    @property
    def context_node_nf(self):
        return 0
