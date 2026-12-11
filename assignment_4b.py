from torch_geometric.datasets import Planetoid, TUDataset
from torch_geometric.utils import is_undirected
# OLD: hard dependency on torch_scatter, which has no wheel for newer torch versions
# from torch_scatter import scatter
# NEW: use torch_scatter if installed, otherwise PyG's built-in scatter (same call signature)
try:
    from torch_scatter import scatter
except ImportError:
    from torch_geometric.utils import scatter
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
        self.layer1 = GCNLayer(input_features, hidden_features).to(device)
        self.layer2 = GCNLayer(hidden_features, output_size).to(device)

    def forward(self, X, A_hat):
        X = self.layer1(X, A_hat)
        X = F.relu(X)
        X = self.layer2(X, A_hat)
        return X
    
class GraphClassifier(torch.nn.Module):
    def __init__(self, input_features, hidden_features, output_size):
        super().__init__()
        self.gcn = GCN(input_features, hidden_features, hidden_features)
        self.out = torch.nn.Linear(hidden_features, output_size)
    
    def forward(self, x, a_hat_sub_b, batch_indices):
        x = self.gcn(x, a_hat_sub_b)
        x = F.relu(x)
        x = scatter(x, batch_indices, dim=0, reduce='max')
        x = self.out(x).squeeze(-1)
        return x
    

def get_a_norm(data):
    """
    Applies symmetric normalization to an input adjacency matrix.
    Since the assignment requires that the output must be a sparse matrix,
    we convert the coo_array to a coo_matrix. 
    """
    a = build_adjacency(data)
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

def train(
        model, 
        dataset, 
        epochs, 
        lr, 
        test=False, 
        batch_size=3, 
        data_name='cora', 
        print_epoch=False,
        save=False,
):
    model = model.to(device)
    
    if data_name == 'cora':
        data = dataset[0].to(device)
        a_hat = get_a_norm(data)
        a_hat_torch = to_sparse_tensor(a_hat).to(device)
    else:
        train_dataset, val_dataset, test_dataset = dataset
        train_batches = create_batches(train_dataset, batch_size=batch_size)
        val_batches = create_batches(val_dataset, batch_size=batch_size)
        test_batches = create_batches(test_dataset, batch_size=batch_size)
        criterion = torch.nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr)
    val_accuracy = []
    train_loss = []
    for epoch in range(1, epochs + 1):
        # Training
        model.train()

        if data_name == 'cora':
            optimizer.zero_grad()
            out = model(data.x, a_hat_torch)
            loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
            loss.backward()
            optimizer.step()
            train_loss.append(loss.item())

            # Validation
            accuracy = eval_model(model, dataset, 'val', 
                                  a_hat_torch=a_hat_torch, 
                                  data_name=data_name)
            val_accuracy.append(accuracy)
        else:
            batch_losses = []
            for batch in train_batches:
                optimizer.zero_grad()
                a_hat_sub_b, x, batch_indices, labels = tuple(batch)
                out = model(x, a_hat_sub_b, batch_indices)
                loss = criterion(out, labels)
                loss.backward()
                optimizer.step()
                batch_losses.append(loss.item())
            train_loss.append(np.mean(batch_losses))

            # Validation
            accuracy = eval_model(model, val_batches, 'val', 
                                  data_name=data_name, batch_size=batch_size)
            val_accuracy.append(accuracy)
            if print_epoch and epoch % 100 == 0: 
                print(f'Epoch {epoch}. VA: {accuracy}')
    
    # Testing
    if data_name == 'cora':
        test_accuracy = eval_model(model, dataset, 'test', 
                                   a_hat_torch=a_hat_torch, 
                                   data_name=data_name) if test else None
    else:
        test_accuracy = eval_model(model, test_batches, 'test',
                                   data_name=data_name, 
                                   batch_size=batch_size) if test else None
        
    # Save the model
    if save:
        PATH = f'./models/{data_name}_e{epochs}_lr{lr}_bs{batch_size}.pt'
        torch.save(model.state_dict(), PATH)

    return train_loss, val_accuracy, test_accuracy

def eval_model(
        model, 
        dataset, 
        split, 
        a_hat_torch=None, 
        data_name='cora',
        batch_size=3,
):
    model.eval()
    correct = 0

    if data_name == 'cora':
        data = dataset[0].to(device)
        mask = data.val_mask if split == 'val' else data.test_mask
        with torch.no_grad():
            out = model(data.x, a_hat_torch)
            predictions = out[mask].argmax(dim=1)
            correct = (predictions == data.y[mask]).sum().item()
        accuracy = correct / mask.sum().item()
    else:
        batches = dataset
        batch_correct = []
        num_graphs = 0  # NEW: count the actual number of graphs evaluated
        for batch in batches:
            a_hat_sub_b, x, batch_indices, labels = tuple(batch)

            with torch.no_grad():
                out = model(x, a_hat_sub_b, batch_indices)
                predictions = F.sigmoid(out) > 0.5
                correct = (predictions == labels).sum().item()
                batch_correct.append(correct)
                num_graphs += labels.numel()  # NEW: last batch can be smaller than batch_size
        # OLD: assumed every batch is full, so the denominator was too large when the
        # last batch is partial (e.g. 111 val graphs, batch size 32 -> divided by 128)
        # accuracy = np.sum(batch_correct) / (len(dataset) * batch_size)
        accuracy = np.sum(batch_correct) / num_graphs  # NEW: divide by true graph count
    return accuracy

def explore_graph(data):
    num_nodes, num_edges = data.num_nodes, data.num_edges
    num_features, num_classes = data.num_node_features, dataset.num_classes
    print(data)
    print("Label:", data.y)
    print("Number of nodes:", num_nodes)
    print("Number of edges:", num_edges)
    print("Dimension of the feature vectors:", num_features)
    print("Number of targets:", num_classes, "\n")
    return num_nodes, num_edges, num_features, num_classes

def q1_to_7(dataset):
    # Question 1, exploring the data
    data = dataset[0].to(device)
    _, _, num_features, _ = explore_graph(data)

    # Question 2, undirected data
    print("Edge index:", data.edge_index)
    print("Is graph undirected?:", is_undirected(data.edge_index))

    # Question 3, adjacency and degree matrix
    ### Adjacency matrix
    adjacency = build_adjacency(data)

    ### Degree matrix, sum method of sparce matrices
    degree_per_node = np.asarray(adjacency.sum(axis=1)).flatten()
    degree = sp.sparse.diags(degree_per_node, dtype=np.float32)

    print("\nAdjacency and Degree matrices")
    print(type(adjacency), adjacency.dtype, adjacency.shape)
    print(type(degree), degree.dtype, degree.shape, "\n")

    # Question 5, normalized adjacency matrix
    A_hat = get_a_norm(data)

    # Question 6, sparse pytorch tensor    
    A_hat_torch = to_sparse_tensor(A_hat).to(device)

    print("A-hat torch")
    print(type(A_hat_torch), A_hat_torch.layout, A_hat_torch.dtype, A_hat_torch.shape)
    print(A_hat_torch.to_dense()[:4, :4], "\n")

    # Question 7, GCN layer
    layer = GCNLayer(num_features, 8).to(device)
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

def experiment(dataset, epochs=100, configs=[(1e-3, 3)], 
               data_name='cora', print_epoch=False, save=True):
    if data_name == 'cora':
        num_features, num_classes = dataset[0].num_node_features, dataset.num_classes
    else:
        num_features, num_classes = dataset[0][0].num_node_features, dataset[0].num_classes
    hidden_features = 32

    for lr, batch_size in configs:
        if data_name == 'cora':
            print(f'LR: {lr}\t| Starting training...')
            model = GCN(
                input_features=num_features, 
                hidden_features=hidden_features, 
                output_size=num_classes,
            )
        else:
            print(f'LR: {lr}    Batch Size: {batch_size}\t| Starting training...')
            
            model = GraphClassifier(
                input_features=num_features,
                hidden_features=hidden_features,
                output_size=1,  # single binary output
            )
        train_loss, val_accuracy, test_accuracy = train(model, dataset, epochs, 
                                                        lr, test=True, 
                                                        batch_size=batch_size, 
                                                        data_name=data_name,
                                                        print_epoch=print_epoch,
                                                        save=save)
        plot_experiment(train_loss, val_accuracy, 
                        f'figures/{data_name}_h{hidden_features}_e{epochs}_lr{lr}_bs{batch_size}.pdf')

        best_val = max(val_accuracy)
        best_epoch = val_accuracy.index(best_val) + 1   # first epoch with the highest accuracy
        print("Best epoch:", best_epoch, "\tBest val acc.:", 
              best_val, "\tFinal epoch val acc.:", val_accuracy[-1])
        
        print('Test accuracy:', test_accuracy, "\n")

def objective(trial, dataset, epochs=30, hidden_features=32, batch_size=3, lr=1e-3):
    if type(dataset) == tuple:  # train, val, test
        data_name = 'proteins'
        batch_size = trial.suggest_categorical('batch_size', [8, 16, 32])
        num_features, num_classes = dataset[0][0].num_node_features, dataset[0].num_classes
        model = GraphClassifier(
            input_features=num_features,
            hidden_features=hidden_features,
            output_size=1,  # single binary output
        )
    else:
        data_name = 'cora'
        # OLD: best values ended up at the upper bound (~1e-2), so the optimum may lie above it
        # lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
        lr = trial.suggest_float('lr', 1e-4, 1e-1, log=True)  # NEW: extended upper bound to 1e-1
        num_features, num_classes = dataset[0].num_node_features, dataset.num_classes
        model = GCN(
            input_features=num_features, 
            hidden_features=hidden_features, 
            output_size=num_classes,
        )
    _, val_accuracy, _ = train(model, dataset, epochs, lr, test=False, 
                               batch_size=batch_size, data_name=data_name, 
                               print_epoch=False, save=False)
    best_val = max(val_accuracy)
    print("trial:", trial.number, "lr:", lr, "best val acc:", best_val)
    return best_val

def optuna_search(dataset, epochs=30, n_trials=20, timeout=3600, data_name='cora', top_k=2):
    # OLD: unseeded sampler, so every search gave different results
    # study = optuna.create_study(direction='maximize')
    study = optuna.create_study(direction='maximize',
                                sampler=optuna.samplers.TPESampler(seed=0))  # NEW: reproducible search
    study.optimize(lambda trial: objective(trial, dataset, epochs=epochs), n_trials=n_trials, timeout=timeout)
    print()
    print("Best validation accuracy:", study.best_value)
    print("Best params:", study.best_params)

    # NEW: return the top_k learning rates (by best validation accuracy) so experiment() can use them
    finished = [t for t in study.trials if t.value is not None]
    best_trials = sorted(finished, key=lambda t: t.value, reverse=True)[:top_k]
    best_lrs = [t.params['lr'] for t in best_trials]
    print(f"Top {top_k} learning rates:", best_lrs, "\n")
    return best_lrs

def q10(dataset):
    # printing the data properties
    data = dataset[0]
    print("Train nodes: ", data.train_mask.sum().item())
    print("Validation nodes: ", data.val_mask.sum().item())
    print("Test nodes: ", data.test_mask.sum().item())
    print("Total nodes: ", data.num_nodes, "\n")

def q11(dataset):
        print("Number of graphs:", len(dataset), "\n")
        data = dataset[0]
        explore_graph(data)

        node_count, edge_count = [], []
        for i in range(len(dataset)):
            data = dataset[i]
            node_count.append(data.num_nodes)
            edge_count.append(data.num_edges)
        print('Mean node count:', np.mean(node_count).round(0))
        print('Mean edge count:', np.mean(edge_count).round(0), "\n")

def train_val_test_split(dataset):
    """Q12: Split the proteins dataset into 80% train, 10% val, 10% test."""
    indices = torch.randperm(n=len(dataset))
    val_idx = 80 * len(dataset) // 100
    test_idx = val_idx + (len(dataset) - val_idx) // 2
    train_indices = indices[:val_idx]
    valid_indices = indices[val_idx:test_idx]
    test_indices = indices[test_idx:]
    train_dataset = dataset[train_indices]
    valid_dataset = dataset[valid_indices]
    test_dataset = dataset[test_indices]
    return train_dataset, valid_dataset, test_dataset

def prepare_graphs_batch(dataset):
    device = dataset[0].x.device
    adj_matrices, feature_matrices, batch_indices, labels = [], [], [], []
    for i in range(len(dataset)):
        data = dataset[i]
        a_hat = get_a_norm(data)
        adj_matrices.append(a_hat)
        feature_matrices.append(data.x)
        batch_indices.append(torch.tensor(data.num_nodes * [i], device=device))
        labels.append(data.y.float())
    a_hat_sub_b = sp.sparse.block_diag(adj_matrices, format='coo')
    a_hat_sub_b_tens = to_sparse_tensor(a_hat_sub_b).to(device)
    feature_tens = torch.cat(tuple(feature_matrices), dim=0)
    batch_ind_tens = torch.cat(tuple(batch_indices), dim=0)
    label_tens = torch.cat(tuple(labels), dim=0)
    return a_hat_sub_b_tens, feature_tens, batch_ind_tens, label_tens

def create_batches(dataset, batch_size=3):
    batches = []
    indices = torch.arange(len(dataset))
    for i in range(0, len(dataset), batch_size):
        batch = indices[i:i + batch_size]
        a_hat_sub_b_tens, feature_tens, batch_ind_tens, label_tens = prepare_graphs_batch(dataset[batch])
        batches.append([a_hat_sub_b_tens, feature_tens, batch_ind_tens, label_tens])
    return batches


if __name__ == '__main__':
    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else 'cpu'
    print(
        '\nAccelerator available:', torch.accelerator.is_available(),
        '\nDevice:', device, '\n'
    )
    torch.manual_seed(0)
    torch.sparse.check_sparse_tensor_invariants.disable()

    # Cora
    dataset = Planetoid(root='data/Planetoid', name='Cora')  # Q1-10  (NEW: uncommented for Q9 rerun)
    q1_to_7(dataset)
    q10(dataset)

    ### Q9: GCNs for semi-supervised node classification
    # OLD: experiment ran with learning rates copied by hand from an earlier Optuna run
    # (made while validation still used the test set), and Optuna came after experiment
    # experiment(dataset, epochs=100, configs=[(9.979e-3, None), (9.072e-3, None)], data_name='cora')
    # optuna_search(dataset, epochs=10, n_trials=1000, timeout=3600, data_name='cora')

    # NEW: first search the learning rate on the validation set (100 epochs per trial, same as
    # the final runs), then train the two best learning rates and evaluate them on the test set
    best_lrs = optuna_search(dataset, epochs=100, n_trials=50, timeout=3600, data_name='cora')
    experiment(dataset, epochs=100, configs=[(lr, None) for lr in best_lrs], data_name='cora')

    # TU: Proteins  
    #dataset = TUDataset(root='data/TU', name='PROTEINS', use_node_attr=True).to(device)
    #q11(dataset)  # data exploration

    ### Question 14-16: Graph classifier
    #torch.manual_seed(0)  # NEW: reseed so the split is the same whether or not the Cora part ran first
    #dataset = train_val_test_split(dataset)
    #experiment(dataset, epochs=5000, configs=[(1e-3, 890), (1e-3, 32), (1e-3, 16), (1e-3, 8), (1e-3, 4)],
               #data_name='proteins', print_epoch=False) # Both full batch & minibatch
