import random
from collections import deque

"""
IMPLEMENTATION OF TREAP FOR FAST INSERTION OF SORTED ARRAYS AND READING OF PERCENTILES
"""

class Node:
    def __init__(self, key, freq):
        self.key = key
        self.freq = freq
        self.priority = random.random()
        self.left = self.right = None
        self.subtree_count = freq

def update(node: Node):
    node.subtree_count = node.freq
    if(node.left):
        node.subtree_count += node.left.subtree_count
    if(node.right):
        node.subtree_count += node.right.subtree_count
    return node.subtree_count

# T1, T2 and T3 are subtrees of the tree rooted with y
# (on left side) or x (on right side)
#			  y							  x
#			 / \	 Right Rotation		 / \
#			x   T3   – – – – – – – >	T1  y
#		   / \	     < - - - - - - -	   / \
#		 T1  T2	     Left Rotation		 T2   T3 

def rotate_right(y: Node):
    x = y.left
    T2 = x.right
    x.right = y
    y.left = T2
    update(y)
    update(x)
    return x

def rotate_left(x: Node):
    y = x.right
    T2 = y.left
    y.left = x
    x.right = T2
    update(x)
    update(y)
    return y

def treap_insert(root: Node, key, freq):
    if(root is None):
        return Node(key, freq)
    
    if(root.key == key):
        root.freq += freq
    elif(key < root.key):
        root.left = treap_insert(root.left, key, freq)
        if(root.left.priority > root.priority):
            root = rotate_right(root)
    else:
        root.right = treap_insert(root.right, key, freq)
        if(root.right.priority > root.priority):
            root = rotate_left(root)
    
    update(root)
    return root

def treap_delete(root: Node, key, freq):
    if(root is None):
        return None
    
    if(key == root.key):
        if(root.freq > freq):
            root.freq -= freq
        else:
            if(root.left is None):
                return root.right
            elif(root.right is None):
                return root.left
            else:
                if(root.left.priority < root.right.priority):
                    root = rotate_left(root)
                    root.left = treap_delete(root.left, key, freq)
                else:
                    root = rotate_right(root)
                    root.right = treap_delete(root.right, key, freq)
    elif(key < root.key):
        root.left = treap_delete(root.left, key, freq)
    else:
        root.right = treap_delete(root.right, key, freq)
    
    update(root)
    return root

def kth_element(root: Node, k):
    if(root is None):
        return None
    
    left_count = root.left.subtree_count if root.left else 0
    if(k <= left_count):
        return kth_element(root.left, k)
    elif(k <= left_count + root.freq):
        return root.key
    else:
        return kth_element(root.right, k - left_count - root.freq)

class WeightedTreap:
    def __init__(self):
        self.root = None
    
    def insert(self, key, freq):
        self.root = treap_insert(self.root, key, freq)
    
    def delete(self, key, freq):
        self.root = treap_delete(self.root, key, freq)
    
    def kth(self, k):
        return kth_element(self.root, k)
    
    def total_count(self):
        return self.root.subtree_count if self.root else 0

"""
TESTING FUNCTIONS
"""
def test_treap():
    t1 = WeightedTreap()
    t1.insert(4,5)
    t1.insert(2,3)
    t1.insert(5,2)
    t1.insert(1,2)
    t1.insert(3,3)
    vals = [1,1,2,2,2,3,3,3,4,4,4,4,4,5,5]
    for i, val in enumerate(vals):
        assert(t1.kth(i+1) == val)
    t1.delete(3,2)
    t1.delete(2,1)
    t1.delete(2,2)
    t1.delete(5,1)
    vals = [1,1,3,4,4,4,4,4,5]
    for i, val in enumerate(vals):
        assert(t1.kth(i+1) == val)

    t2 = WeightedTreap()
    t2.insert(1,1)
    t2.insert(2,1)
    t2.insert(5,1)
    t2.insert(3,1)
    t2.insert(4,1)
    vals = [1,2,3,4,5]
    for i, val in enumerate(vals):
        assert(t2.kth(i+1) == val)
    t2.delete(3,1)
    t2.delete(5,1)
    vals = [1,2,4]
    for i, val in enumerate(vals):
        assert(t2.kth(i+1) == val)
    print("Weighted treap test passed")

def main():
    test_treap()

if __name__ == "__main__":
    main()