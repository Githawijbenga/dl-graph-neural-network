# download data
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import is_undirected
import numpy as np
import scipy.sparse

data = Planetoid(root='data/Planetoid', name='Cora')[0]

#question 1, exploring the data
print(data)
print("number of nodes: ", data.num_nodes)
print("number of edges: ", data.num_edges)
print("dimension of the feature vectors: ", data.num_node_features)
print("number of targets: ", Planetoid(root='data/Planetoid', name='Cora').num_classes)

#question 2, undirected data
print(data.edge_index)
print(is_undirected(data.edge_index))

#question 3, adjacency and degree matrix

num_nodes = data.num_nodes
source, target = data.edge_index.numpy()

# adjacency matrix
adjacency = scipy.sparse.coo_matrix((np.ones(data.num_edges), (source,target)), shape=(num_nodes,num_nodes), dtype=np.float32)

# degree matrix, sum method of sparce matrices
degree_per_node = np.asarray(adjacency.sum(axis=1)).flatten()
degree = scipy.sparse.diags(degree_per_node, dtype=np.float32)

print(type(adjacency), adjacency.dtype, adjacency.shape)
print(type(degree), degree.dtype, degree.shape)
