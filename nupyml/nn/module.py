"""Module base class and containers."""
import numpy as np

from ..autograd import Tensor


class Parameter(Tensor):
    __slots__ = ()

    def __init__(self, data):
        super().__init__(data, requires_grad=True)


def _leaves(value, path, is_buffer, seen):
    """Yield ``(path, leaf)`` for each Parameter, Module and buffer in ``value``."""
    if isinstance(value, (Parameter, Module)) or (is_buffer and isinstance(value, np.ndarray)):
        yield path, value
    elif isinstance(value, (list, tuple, dict)) and id(value) not in seen:
        seen.add(id(value))
        items = value.items() if isinstance(value, dict) else enumerate(value)
        for key, item in items:
            yield from _leaves(item, f"{path}.{key}", is_buffer, seen)


def _cast_leaves(value, dtype, is_buffer, seen):
    """Return ``value`` with its floating-point leaves cast to ``dtype``.

    Parameters are cast in place. Buffer arrays are cast only when their
    dtype is floating point, so integer buffers keep their dtype. A
    container is rebuilt only when a leaf inside it changed.
    """
    if isinstance(value, Parameter):
        value.data = value.data.astype(dtype, copy=False)
        return value
    if is_buffer and isinstance(value, np.ndarray):
        if np.issubdtype(value.dtype, np.floating):
            return value.astype(dtype, copy=False)
        return value
    if isinstance(value, (list, tuple, dict)) and id(value) not in seen:
        seen.add(id(value))
        if isinstance(value, dict):
            cast = {k: _cast_leaves(v, dtype, is_buffer, seen) for k, v in value.items()}
            if all(cast[k] is v for k, v in value.items()):
                return value
            return cast
        cast = [_cast_leaves(v, dtype, is_buffer, seen) for v in value]
        if all(new is old for new, old in zip(cast, value)):
            return value
        return tuple(cast) if isinstance(value, tuple) else cast
    return value


class Module:
    """Base class. Parameters, child modules and buffers are found by walking
    the instance attributes, including lists, tuples and dicts of them.
    ``buffers`` names the ndarray attributes that belong to the saved state.

    Each call of ``parameters()``, ``zero_grad()``, ``train()`` or
    ``state_dict()`` reads every element of those containers, so keep large
    plain data (a vocabulary, a data set) out of list and dict attributes.
    ``load_state_dict`` keeps the current dtype of each parameter and buffer.
    ``astype`` casts floating-point parameters and buffers in place; integer
    buffers keep their dtype. It supports only float32 and float64."""

    buffers = ()
    training = True

    def _members(self):
        for name, value in vars(self).items():
            yield from _leaves(value, name, name in self.buffers, set())

    def _walk(self, prefix, seen):
        if id(self) in seen:
            return
        seen.add(id(self))
        yield prefix, self
        for path, value in self._members():
            if isinstance(value, Module):
                yield from value._walk(f"{prefix}{path}.", seen)

    def modules(self):
        return [m for _, m in self._walk("", set())]

    def _named(self, kind):
        seen = set()
        for prefix, m in self._walk("", set()):
            for path, value in m._members():
                if isinstance(value, kind) and id(value) not in seen:
                    seen.add(id(value))
                    yield prefix + path, value

    def named_parameters(self):
        return list(self._named(Parameter))

    def named_buffers(self):
        return list(self._named(np.ndarray))

    def parameters(self):
        return [p for _, p in self._named(Parameter)]

    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()

    def train(self, mode=True):
        for m in self.modules():
            m.training = mode
        return self

    def eval(self):
        return self.train(False)

    def astype(self, dtype):
        """Cast floating-point parameters and buffers in place and return this module.

        Only float32 and float64 are supported. Existing gradients are not
        cast; call ``zero_grad()`` before this method after a backward pass.
        """
        dtype = np.dtype(dtype)
        if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError("astype supports only float32 and float64")
        for _, module in self._walk("", set()):
            for name, value in vars(module).items():
                cast = _cast_leaves(value, dtype, name in module.buffers, set())
                if cast is not value:
                    setattr(module, name, cast)
        return self

    def state_dict(self):
        return {name: v.data.copy() if isinstance(v, Parameter) else v.copy()
                for name, v in self.named_parameters() + self.named_buffers()}

    def _older_state(self, state, prefix):
        """``state`` with the names of an older version of this module changed to its own names.

        ``prefix`` is the place of this module in the model that ``state`` belongs to.
        """
        return state

    def load_state_dict(self, state):
        for prefix, module in self._walk("", set()):
            state = module._older_state(state, prefix)
        own = dict(self.named_parameters() + self.named_buffers())
        missing = set(own) - set(state)
        unexpected = set(state) - set(own)
        if missing or unexpected:
            raise KeyError(f"state_dict mismatch: missing={sorted(missing)}, "
                           f"unexpected={sorted(unexpected)}")
        for name, v in own.items():
            shape = v.data.shape if isinstance(v, Parameter) else v.shape
            if shape != state[name].shape:
                raise ValueError(f"shape mismatch for {name}: "
                                 f"{shape} vs {state[name].shape}")
            if isinstance(v, Parameter):
                v.data = np.array(state[name], dtype=v.data.dtype)
            else:
                v[...] = state[name]

    def save(self, path):
        np.savez(path, **self.state_dict())

    def load(self, path):
        with np.load(path) as data:
            self.load_state_dict({k: data[k] for k in data.files})

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):
        raise NotImplementedError


class Sequential(Module):
    def __init__(self, *layers):
        super().__init__()
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def __getitem__(self, i):
        return self.layers[i]

    def __len__(self):
        return len(self.layers)


class ModuleList(Module):
    def __init__(self, modules=()):
        super().__init__()
        self.layers = list(modules)

    def append(self, module):
        self.layers.append(module)
        return self

    def __iter__(self):
        return iter(self.layers)

    def __getitem__(self, i):
        return self.layers[i]

    def __len__(self):
        return len(self.layers)


__all__ = ["Parameter", "Module", "Sequential", "ModuleList"]
