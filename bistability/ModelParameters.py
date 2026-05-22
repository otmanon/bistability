"""
Differentiable simulation parameter classes.

Each energy term has its own Parameter class holding only the parameters
it uses. Parameters can be composed by passing term-specific param objects.
"""
class Param:
    """Wrapper for a single differentiable parameter value."""

    def __init__(self, value, requires_grad=False):
        self.value = value
        self.requires_grad = requires_grad
        self.grad = None


def _flatten_term_params(*term_param_objects):
    """Merge term-specific param objects into a flat dict of name -> Param."""
    result = {}
    for obj in term_param_objects:
        for name, param in obj.items():
            if hasattr(param, "requires_grad"):
                result[name] = param
            else:
                result[name] = Param(param, requires_grad=False)
    return result


class Parameters:
    """
    Aggregated parameters for a DiffModel.

    Accepts either:
    - **entries: keyword args (name -> Param), for backward compatibility
    - *term_param_objects: MassSpringParameters, ContactParameters, etc.
    """

    def __init__(self, *term_param_objects, **entries):
        if term_param_objects and not entries:
            entries = _flatten_term_params(*term_param_objects)
        for k, v in entries.items():
            setattr(self, k, v)

    def items(self):
        return self.__dict__.items()