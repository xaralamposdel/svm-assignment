import torch.nn as nn

class MLP_Hinge(nn.Module):
        def __init__(self, input_dim, hidden_dim, output_dim):
            super(MLP_Hinge, self).__init__()
            self.fc1 = nn.Linear(input_dim, hidden_dim)  # hidden layer
            self.relu = nn.ReLU()                        # activation function
            self.fc2 = nn.Linear(hidden_dim, output_dim) # output layer

        def forward(self, x):
            out = self.fc1(x)
            out = self.relu(out)
            out = self.fc2(out)
            return out