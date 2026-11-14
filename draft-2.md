# Force Directed Graph embedding

$z_i \in \mathbb{R}^d$ the embedding of the $i$-th node in a $d$-dimensional space.. f

We assume that each graph node is a massive object that can move through the embedding space under the net force exerted on it from other nodes. The equilibrium state is where all net forces are zero. We attempt to encode the graph topology, i.e. shortest path distances, in the force functions.

## Force and Embedding

We start with this the following:

$z_i^{(t+1)} = z_i^{(t)} - \alpha_iF(z_i^{(t)})$


This equation can be derived from Kinematics and Force formula or from the energy formulation.

$\mathbf{Z}^T = [x_1, ... , x_n]$

$\mathbf{Z} \in \mathbb{R}^{n\times d}$


### Kinematics and Force

(taking x instead of z)

x - x_0 = 1/2*a*t + v_0*t 

let v_0 = 0 and a = F/m (F is the force on the object and m is its mass) and \Delta t = 1 and with some massaging we get 

\Delta x = F/2m.

From here on, we can arrive at the gradient formula.

NOTE: We some other mathematical maneuver we can also arrive at other equations with velocity or momentum included. 

### Energy function

Let U = \integral F(z_i) with F(z_i) being the net force on the i-th object.

# Minimization

The goal is to find $\mathbf{X}^*$ such that $F(z_i)=0$ achieving zero gradient or minimum energy.

## Force function

Let $F(z_i) = \sum_{j\in V_i} F(z_i, z_j)$ with $V_i \subseteq V$

$F(z_i, z_j) = f(||z_j-z_i||, h_{ij})\frac{z_j-z_i}{||z_j-z_i||}$

And $f$ is a scalar function.

### Set of node pairs

**All pairs:**

we let $V_i = V$. All node pairs interact, exerting force on each other. Complexity is $O(n^2)$.

**Some pairs:**

The goal here is reducing computational complexity. 
Let $V_i$ be a set of nodes discovered by another algorithm such as random walk. Also let $h_{ij}$ be the estimated shortest path distance. Complexiy is $O(n|V_{i}|_{avg})$, $|V_{i}|_{avg}$ is the average degree.

### Force functions

**Uniform force:**

As if there is a spring between each interacting node pair.

$f(x, h) = x.e^{-h+1} -h.e^{-x}$

**Non-uniform force:**

Let $f(x, h) = [(x-1) \text{ if } h=1] \text{ or } [(-he^{-x}) \text{ if } h>1]$.

Neighboring nodes have a spring between them, and the non-neighboring interacting nodes have only repulsive force between them.

## Constraint

One of the most important constraints is that the system needs a connected graph. Our approach is to let $h_{ij} = h_max + 1$ for disconnected interacting nodes.