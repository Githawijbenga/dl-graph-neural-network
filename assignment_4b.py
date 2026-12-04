from torch_geometric.datasets import Planetoid
from torch_geometric.utils import is_undirected
import matplotlib.pyplot as plt
import numpy as np
import scipy as sp
import torch.nn.functional as F
import torch
import optuna


class GCNLayer(torch.nn.Module):
    """
    Graph convolutional network layer with 'c' input features
    and 'd' output filters/feature maps/hidden units.

    Typical values for 'd' include: 8, 16, 32, 64.
    """
    def __init__(self, input_features, output_size):
        super().__init__()
        self.W = torch.nn.Parameter(
            torch.empty(input_features, output_size)
        )
        torch.nn.init.kaiming_uniform_(self.W)

    def forward(self, X, A_hat):
        XW = torch.mm(X, self.W)
        return torch.spmm(A_hat, XW)  # Z = A_hat @ X @ W

class GCN(torch.nn.Module):
    """
    A model with two GCN layers and 'c' input features,
    'd' filters/feature maps/hidden units for the first layer,
    and an output dimension 'k' (i.e., the number of classes).

    Typical values for 'd' include: 8, 16, 32, 64.

    The input-to-hidden weight matrix W(0) has shape (c, d) and 
    the hidden-to-output weight matrix W(1) has shape (d, k).
    """
    def __init__(self, input_features, hidden_features, output_size):
        super().__init__()
        self.layer1 = GCNLayer(input_features, hidden_features)
        self.layer2 = GCNLayer(hidden_features, output_size)

    def forward(self, X, A_hat):
        X = self.layer1(X, A_hat)
        X = F.relu(X)
        X = self.layer2(X, A_hat)
        return X
    

def normalize_adj(a):
    """
    Applies symmetric normalization to an input adjacency matrix.
    Since the assignment requires that the output must be a sparse matrix,
    we convert the coo_array to a coo_matrix. 
    """
    a_tilde = sp.sparse.coo_array(a + np.eye(a.shape[0]))
    a_tilde_degree_vector = a_tilde.sum(axis=1)
    d_tilde = sp.sparse.coo_array(np.diag(a_tilde_degree_vector))
    a_hat = d_tilde ** (-0.5) @ a_tilde @ d_tilde ** (-0.5)
    return sp.sparse.coo_matrix(a_hat)

def to_sparse_tensor(a_hat):
        rows = torch.tensor(a_hat.row, dtype=torch.long)
        columns = torch.tensor(a_hat.col, dtype=torch.long)
        indices = torch.stack([rows, columns])
        values = torch.tensor(a_hat.data, dtype=torch.float)

        a_hat_torch = torch.sparse_coo_tensor(
            indices, values, size=a_hat.shape, dtype=torch.float
        )
        return a_hat_torch

def build_adjacency(data):
    num_nodes, num_edges = data.num_nodes, data.num_edges
    source, target = data.edge_index.cpu().numpy()
    adjacency = sp.sparse.coo_matrix(
        (np.ones(num_edges), (source, target)), 
        shape=(num_nodes, num_nodes), dtype=np.float32
    )
    return adjacency

def train(model, data, epochs, lr, test=False):
    model, data = model.to(device), data.to(device)
    adjacency = build_adjacency(data)
    a_hat = normalize_adj(adjacency)
    a_hat_torch = to_sparse_tensor(a_hat).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr)
    val_accuracy = []
    train_loss = []
    for epoch in range(1, epochs + 1):
        # Training
        model.train()
        optimizer.zero_grad()
        out = model(data.x, a_hat_torch)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
        train_loss.append(loss.item())

        # Validation
        accuracy = eval_model(model, data, a_hat_torch, 'test')
        val_accuracy.append(accuracy)
    
    # Testing
    test_accuracy = eval_model(model, data, a_hat_torch, 'test') if test else None
    return train_loss, val_accuracy, test_accuracy

def eval_model(model, data, a_hat_torch, split):
    mask = data.val_mask if split == 'val' else data.test_mask
    model.eval()
    correct = 0

    with torch.no_grad():
        out = model(data.x, a_hat_torch)
        predictions = out[mask].argmax(dim=1)
        correct = (predictions == data.y[mask]).sum().item()
    
    accuracy = correct / mask.sum().item()
    return accuracy

def q1_to_7(dataset):
    # Question 1, exploring the data
    data = dataset[0].to(device)
    num_nodes, num_edges = data.num_nodes, data.num_edges
    num_features, num_classes = data.num_node_features, dataset.num_classes
    print(data)
    print("number of nodes: ", num_nodes)
    print("number of edges: ", num_edges)
    print("dimension of the feature vectors: ", num_features)
    print("number of targets: ", num_classes, "\n")

    # Question 2, undirected data
    print(data.edge_index)
    print("Is graph undirected?: ", is_undirected(data.edge_index))

    # Question 3, adjacency and degree matrix
    source, target = data.edge_index.cpu().numpy()

    #   Adjacency matrix
    adjacency = sp.sparse.coo_matrix((np.ones(num_edges), (source, target)), 
                                        shape=(num_nodes, num_nodes), dtype=np.float32)

    #   Degree matrix, sum method of sparce matrices
    degree_per_node = np.asarray(adjacency.sum(axis=1)).flatten()
    degree = sp.sparse.diags(degree_per_node, dtype=np.float32)

    print("\nAdjacency and Degree matrices")
    print(type(adjacency), adjacency.dtype, adjacency.shape)
    print(type(degree), degree.dtype, degree.shape, "\n")

    # Question 5, normalized adjacency matrix
    A_hat = normalize_adj(adjacency)

    # Question 6, sparse pytorch tensor    
    A_hat_torch = to_sparse_tensor(A_hat).to(device)

    print(type(A_hat_torch), A_hat_torch.layout, A_hat_torch.dtype, A_hat_torch.shape)
    print(A_hat_torch.to_dense()[:4, :4], "\n")

    # Question 7, GCN layer
    layer = GCNLayer(num_features, 8)
    Z = layer(data.x, A_hat_torch)
    print("Z shape: ", Z.shape, "\n")

def plot_experiment(train_loss, val_accuracy, filename):
    fig, ax = plt.subplots(1, 2)
    ax[0].plot(train_loss)
    ax[0].set_xlabel('epoch')
    ax[0].set_ylabel('loss')
    ax[0].set_yscale('log')

    ax[1].plot(val_accuracy)
    ax[1].set_xlabel('epoch')
    ax[1].set_ylabel('accuracy')
    ax[1].set_yscale('log')
    plt.tight_layout()
    plt.savefig(filename)

def experiment(dataset, epochs=100, configs=[1e-3]):
    data = dataset[0].to(device)
    num_features, num_classes = data.num_node_features, dataset.num_classes
    hidden_features = 32
    model = GCN(
        input_features=num_features, 
        hidden_features=hidden_features, 
        output_size=num_classes,
    )
    for lr in configs:
        print(f'LR: {lr}\t| Starting training...')
        train_loss, val_accuracy, test_accuracy = train(model, data, epochs, lr, test=True)
        plot_experiment(train_loss, val_accuracy, f'figures/{hidden_features}_{epochs}_{lr}.pdf')

        best_val = max(val_accuracy)
        best_epoch = val_accuracy.index(best_val) + 1   # first epoch with the highest accuracy
        print("Best epoch:", best_epoch, "\tBest val acc.:", 
              best_val, "\tFinal epoch val acc.:", val_accuracy[-1])
        
        print('Test accuracy:', test_accuracy, "\n")

def objective(trial, dataset, epochs=30):
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)

    data = dataset[0].to(device)
    num_features, num_classes = data.num_node_features, dataset.num_classes
    hidden_features = 32
    model = GCN(
        input_features=num_features, 
        hidden_features=hidden_features, 
        output_size=num_classes,
    )
    _, val_accuracy, _ = train(model, data, epochs, lr, test=False)
    best_val = max(val_accuracy)
    print("trial:", trial.number, "lr:", lr, "best val acc:", best_val)
    return best_val

def optuna_search(dataset, epochs=30, n_trials=20, timeout=3600):
    study = optuna.create_study(direction='maximize')
    study.optimize(lambda trial: objective(trial, dataset, epochs=epochs), n_trials=n_trials, timeout=timeout)
    print()
    print("Best validation accuracy:", study.best_value)
    print("Best params:", study.best_params)


if __name__ == '__main__':
    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else 'cpu'
    print(
        '\nAccelerator available:', torch.accelerator.is_available(),
        '\nDevice:', device, '\n'
    )
    torch.sparse.check_sparse_tensor_invariants.disable()

    dataset = Planetoid(root='data/Planetoid', name='Cora')

    # Questions 1-7
    #q1_to_7(dataset)

    # Question 9: GCNs for semi-supervised node classification
    #experiment(dataset, epochs=100, configs=[9.979e-3, 9.072e-3])
    #optuna_search(dataset, epochs=10, n_trials=1000, timeout=3600)
    