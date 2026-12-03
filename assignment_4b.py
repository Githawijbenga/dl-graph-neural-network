# download data
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import is_undirected
import numpy as np
import scipy as sp
import torch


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


if __name__ == '__main__':
    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else 'cpu'
    print(
        '\nAccelerator available:', torch.accelerator.is_available(),
        '\nDevice:', device, '\n'
    )

    data = Planetoid(root='data/Planetoid', name='Cora')[0].to(device)

    # Question 1, exploring the data
    print("\n", data)
    print("number of nodes: ", data.num_nodes)
    print("number of edges: ", data.num_edges)
    print("dimension of the feature vectors: ", data.num_node_features)
    print("number of targets: ", Planetoid(root='data/Planetoid', name='Cora').num_classes)

    # Question 2, undirected data
    print("\n", data.edge_index)
    print("Is graph undirected?: ", is_undirected(data.edge_index))

    # Question 3, adjacency and degree matrix
    num_nodes = data.num_nodes
    source, target = data.edge_index.numpy()

    # Adjacency matrix
    adjacency = sp.sparse.coo_matrix((np.ones(data.num_edges), (source,target)), 
                                        shape=(num_nodes,num_nodes), dtype=np.float32)

    # Degree matrix, sum method of sparce matrices
    degree_per_node = np.asarray(adjacency.sum(axis=1)).flatten()
    degree = sp.sparse.diags(degree_per_node, dtype=np.float32)

    print("\nAdjacency and Degree matrices")
    print(type(adjacency), adjacency.dtype, adjacency.shape)
    print(type(degree), degree.dtype, degree.shape, "\n")

    
