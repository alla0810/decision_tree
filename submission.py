from typing import List
from math import log2

class Node:

  """
  This class, Node, represents a single node in a decision tree. It is designed to store information about the tree
  structure and the specific split criteria at each node. It is important to note that this class should NOT be
  modified as it is part of the assignment and will be used by the autograder.

  The attributes of the Node class are:
  - split_dim: The dimension/feature along which the node splits the data (-1 by default, indicating uninitialized)
  - split_point: The value used for splitting the data at this node (-1 by default, indicating uninitialized)
  - label: The class label assigned to this node, which is the majority label of the data at this node. If there is a tie,
    the numerically smaller label is assigned (-1 by default, indicating uninitialized)
  - left: The left child node of this node (None by default). Either None or a Node object.
  - right: The right child node of this node (None by default) Either None or a Node object.
  """

  def __init__(self):
    self.split_dim = -1
    self.split_point = -1
    self.label = -1
    self.left = None
    self.right = None


class Solution:
  """
  Example usage of the Node class to build a decision tree using a custom method called split_node():

  # In the fit method, create the root node and call the split_node() method to build the decision tree
    self.root = Node()
    self.split_node(self.root, data, ..., depth=0)

  def split_node(self, node, data, ..., depth):
      # Your implementation to calculate split_dim, split_point, and label for the given node and data
      # ...

      # Assign the calculated values to the node
      node.split_dim = split_dim
      node.split_point = split_point
      node.label = label

      # Recursively call split_node() for the left and right child nodes if the current node is not a leaf node
      # Remember, a leaf node is one that either only has data from one class or one that is at the maximum depth
      if not is_leaf:
          left_child = Node()
          right_child = Node()

          split_node(left_child, left_data, ..., depth+1)
          split_node(right_child, right_data, ..., depth+1)
  """

  def _entropy(self, labels: List[int]) -> float:
    """Compute entropy Info(D) for a list of class labels."""
    n = len(labels)
    if n == 0:
      return 0.0
    # count label frequencies
    counts = {}
    for y in labels:
      counts[y] = counts.get(y, 0) + 1
    ent = 0.0
    for c in counts.values():
      p = c / n
      if p > 0.0:
        ent -= p * log2(p)
    return ent

  def _majority_label(self, labels: List[int]) -> int:
    """Return majority label with tie-breaking: smaller label on ties."""
    if not labels:
      return -1
    counts = {}
    for y in labels:
      counts[y] = counts.get(y, 0) + 1
    best_label = None
    best_count = -1
    for label, cnt in counts.items():
      if cnt > best_count or (cnt == best_count and (best_label is None or label < best_label)):
        best_count = cnt
        best_label = label
    return best_label

  def _all_same_label(self, labels: List[int]) -> bool:
    if not labels:
      return True
    first = labels[0]
    for y in labels[1:]:
      if y != first:
        return False
    return True

  def _candidate_split_points(self, data: List[List[float]], dim: int) -> List[float]:
    """Generate candidate split points using midpoints of sorted values on given dimension."""
    vals = [row[dim] for row in data]
    if len(vals) <= 1:
      return []
    vals.sort()
    split_points: List[float] = []
    for i in range(len(vals) - 1):
      mid = (vals[i] + vals[i + 1]) / 2.0
      # optional: avoid exact duplicates due to equal neighbors
      if not split_points or abs(mid - split_points[-1]) > 1e-12:
        split_points.append(mid)
    return split_points

  def _build_tree(self,
                  node: Node,
                  data: List[List[float]],
                  labels: List[int],
                  depth: int,
                  max_depth: int = 2) -> None:
    """
    Recursively build the decision tree up to max_depth.
    depth: current depth of this node (root = 0).
    """
    # assign node.label as majority label at this node
    node.label = self._majority_label(labels)

    # stopping conditions: empty, pure node, or reached max depth
    if not data or self._all_same_label(labels) or depth == max_depth:
      # make it a leaf
      node.split_dim = -1
      node.split_point = -1.0
      node.left = None
      node.right = None
      return

    num_features = len(data[0])
    info_D = self._entropy(labels)

    best_gain = -1.0
    best_dim = -1
    best_point = -1.0

    # search over all dimensions and candidate split points
    for dim in range(num_features):
      candidate_points = self._candidate_split_points(data, dim)
      if not candidate_points:
        continue
      for point in candidate_points:
        info_A = self.split_info(data, labels, dim, point)
        gain = info_D - info_A

        if gain > best_gain + 1e-12:
          best_gain = gain
          best_dim = dim
          best_point = point
        elif abs(gain - best_gain) <= 1e-12 and best_gain >= 0.0:
          # tie-breaking: smaller dim, then smaller split_point
          if best_dim == -1 or dim < best_dim or (dim == best_dim and point < best_point):
            best_dim = dim
            best_point = point

    # if no positive gain or no valid split found: leaf
    if best_dim == -1 or best_gain <= 0.0:
      node.split_dim = -1
      node.split_point = -1.0
      node.left = None
      node.right = None
      return

    # perform the best split
    left_data: List[List[float]] = []
    left_labels: List[int] = []
    right_data: List[List[float]] = []
    right_labels: List[int] = []

    for x, y in zip(data, labels):
      if x[best_dim] <= best_point:
        left_data.append(x)
        left_labels.append(y)
      else:
        right_data.append(x)
        right_labels.append(y)

    # if one side is empty, don't split (leaf)
    if not left_data or not right_data:
      node.split_dim = -1
      node.split_point = -1.0
      node.left = None
      node.right = None
      return

    # set node split parameters
    node.split_dim = best_dim
    node.split_point = best_point

    # create children and recurse
    node.left = Node()
    node.right = Node()
    self._build_tree(node.left, left_data, left_labels, depth + 1, max_depth)
    self._build_tree(node.right, right_data, right_labels, depth + 1, max_depth)

  def _predict_one(self, x: List[float]) -> int:
    """Traverse the built tree to predict a single instance."""
    node = self.root
    # follow until leaf (split_dim == -1 or no children)
    while node is not None and node.split_dim != -1 and node.left is not None and node.right is not None:
      if x[node.split_dim] <= node.split_point:
        node = node.left
      else:
        node = node.right
    if node is None:
      # should not normally happen; fallback
      return -1
    return node.label




  def split_info(self, data: List[List[float]], label: List[int], split_dim: int, split_point: float) -> float:
    """
    Compute the information needed to classify a dataset if it's split
    with the given splitting dimension and splitting point, i.e. Info_A in the slides.

    Parameters:
    data (List[List]): A nested list representing the dataset.
    label (List): A list containing the class labels for each data point.
    split_dim (int): The dimension/attribute index to split the data on.
    split_point (float): The value at which the data should be split along the given dimension.

    Returns:
    float: The calculated Info_A value for the given split. Do NOT round this value
    """

    n = len(label)
    if n == 0:
      return 0.0

    left_labels: List[int] = []
    right_labels: List[int] = []

    for x, y in zip(data, label):
      if x[split_dim] <= split_point:
        left_labels.append(y)
      else:
        right_labels.append(y)

    n_left = len(left_labels)
    n_right = len(right_labels)

    # weighted sum of entropies of left and right subsets
    info_left = self._entropy(left_labels)
    info_right = self._entropy(right_labels)

    info_A = 0.0
    if n_left > 0:
      info_A += (n_left / n) * info_left
    if n_right > 0:
      info_A += (n_right / n) * info_right

    return info_A    

  def fit(self, train_data: List[List[float]], train_label: List[int]) -> None:

    self.root = Node()

    """
    Fit the decision tree model using the provided training data and labels.

    Parameters:
    train_data (List[List[float]]): A nested list of floating point numbers representing the training data.
    train_label (List[int]): A list of integers representing the class labels for each data point in the training set.

    This method initializes the decision tree model by creating the root node. It then builds the decision tree starting 
    from the root node
    
    It is important to note that for tree structure evaluation, the autograder for this assignment
    first calls this method. It then performs tree traversals starting from the root node in order to check whether 
    the tree structure is correct. 
    
    So it is very important to ensure that self.root is assigned correctly to the root node
    
    It is best to use a different method (such as in the example above) to build the decision tree.
    """

    # build the tree with maximum depth 2 (root depth = 0)
    self._build_tree(self.root, train_data, train_label, depth=0, max_depth=2)    


  def classify(self, train_data: List[List[float]], train_label: List[int], test_data: List[List[float]]) -> List[int]:
    """
    Classify the test data using a decision tree model built from the provided training data and labels.
    This method first fits the decision tree model using the provided training data and labels by calling the
    'fit()' method.

    Parameters:
    train_data (List[List[float]]): A nested list of floating point numbers representing the training data.
    train_label (List[int]): A list of integers representing the class labels for each data point in the training set.
    test_data (List[List[float]]): A nested list of floating point numbers representing the test data.

    Returns:
    List[int]: A list of integer predictions, which are the label predictions for the test data after fitting
               the train data and labels to a decision tree.
    """

    # train the tree
    self.fit(train_data, train_label)

    # predict each test instance by traversing the tree
    predictions: List[int] = []
    for x in test_data:
      predictions.append(self._predict_one(x))
    return predictions

  """
  Students are encouraged to implement as many additional methods as they find helpful in completing
  the assignment. These methods can be implemented either as class methods of the Solution class or as
  global methods, depending on design preferences.

  For instance, one essential method that must be implemented is a method to build out the decision tree recursively.
  """