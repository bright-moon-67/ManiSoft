from typing import Any, Callable


def build_from_cfg(cls: type, cfg: dict, **kwargs) -> Any:
    """
    Build an instance from the configuration dictionary.

    Args:
        cls: The class to instantiate.
        cfg: Configuration dictionary containing parameters for instantiation.

    Returns:
        An instance of the class.
    """
    return cls(**cfg, **kwargs)


class Registry:
    """
    Advanced registry implementation, supporting decorator registration and
    category grouping
    """

    def __init__(
        self,
        name: str,
        build_func: Callable,
    ):
        self._name = name
        self._build_func = build_func
        self._registry = {}

    def register(self, name: str | None = None):
        """
        Registration decorator

        Args:
            name: Registration name, if None the class name will be used
            category: Category for grouping

        Returns:
            Decorator function
        """

        def decorator(obj):
            key = name if name is not None else obj.__name__
            self._registry[key] = obj
            return obj

        return decorator

    def unregister(self, name: str):
        """
        Cancel registration

        Args:
            name: Object name
            category: Object category

        Returns:
            The removed object, or None if it doesn't exist
        """
        if name in self._registry:
            return self._registry.pop(name)
        return None

    def get(self, name: str, default=None) -> object:
        """
        Get registered object

        Args:
            name: Object name
            category: Object category
            default: Default return value

        Returns:
            The registered object or default value
        """
        return self._registry.get(name, default)

    def build(self, cfg: dict, **kwargs) -> Any:
        """
        Build an instance from the configuration

        Args:
            cfg: Configuration dictionary containing 'type'
            and other parameters

        Returns:
            An instance of the registered class
        """
        args = cfg.copy()

        if 'type' not in args:
            raise ValueError("Configuration must contain 'type' key")

        obj_type = args.pop('type')
        if obj_type not in self._registry:
            raise KeyError(f"Object type '{obj_type}' is not registered")

        return self._build_func(self._registry[obj_type], args, **kwargs)


BACKENDS = Registry(name='backends', build_func=build_from_cfg)
ENVIRONMENTS = Registry(name='environments', build_func=build_from_cfg)
POLICIES = Registry(name='policies', build_func=build_from_cfg)
