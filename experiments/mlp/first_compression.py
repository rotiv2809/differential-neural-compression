import torch

from differential_neural_compression.models import TeacherMLP


torch.manual_seed(42)

teacher = TeacherMLP()
x = torch.randn(1024, 4)
y = teacher(x)

print(y.shape)
print(teacher)

for name, param in teacher.named_parameters():
    print(name, param.shape)