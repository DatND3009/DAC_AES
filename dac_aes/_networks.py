from torch import nn


def initialize(layer):
    """Apply Xavier weights and zero biases to linear layers."""
    if isinstance(layer, nn.Linear):
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)


class FloatInputSequential(nn.Sequential):
    def forward(self, inputs):
        """Cast inputs to the first layer's dtype before evaluating the MLP."""
        return super().forward(inputs.to(self[0].weight.dtype))


def mlp(inputs, outputs, width):
    """Build a two-hidden-layer ReLU MLP that accepts the input coordinate dtype."""
    model = FloatInputSequential(
        nn.Linear(inputs, width), nn.ReLU(),
        nn.Linear(width, width), nn.ReLU(),
        nn.Linear(width, outputs),
    )
    model.apply(initialize)
    return model
