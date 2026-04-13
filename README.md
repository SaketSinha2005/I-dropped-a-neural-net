# droppedaneuralnet

This repository contains the reconstruction of a dropped residual trading model from saved linear layer pieces and historical data.

## Problem

A neural network was broken into independent weight pieces:

- 96 layers forming 48 residual `Block`s:
  - `inp = nn.Linear(in_dim, hidden_dim)`
  - `activation = nn.ReLU()`
  - `out = nn.Linear(hidden_dim, in_dim)`
- 1 final `LastLayer`:
  - `layer = nn.Linear(in_dim, out_dim)`

The goal is to recover the permutation of the 97 pieces and rebuild the original network using the available data.

This problem decomposes into two subproblems:

1. **Pairing** — match each input projection with its corresponding output projection  
2. **Ordering** — arrange the reconstructed blocks in the correct sequence  

The total search space is extremely large:
\[
(48!)^2 \approx 10^{122}
\]
making brute force infeasible.

---

## Approach

### 1. Pairing (Block Reconstruction)

Each residual block consists of:
\[
W_{out}^{(j)} W_{in}^{(i)}
\]

Correctly paired blocks exhibit a **negative diagonal structure** due to training stability (dynamic isometry). This leads to a strong signal in the trace of the product matrix.

A similarity score is computed as:

\[
d(i, j) = \frac{|\text{tr}(W_{out}^{(j)} W_{in}^{(i)})|}{\|W_{out}^{(j)} W_{in}^{(i)}\|_F}
\]

Correct pairs have significantly higher scores than incorrect ones, enabling reliable matching.

All pairwise scores are computed and the optimal assignment is solved using the Hungarian algorithm.

---

### 2. Network Reconstruction

After pairing:

- Each matched `(W_in, W_out)` forms a residual block
- The full model is reconstructed as:
    `x → Block₁ → Block₂ → ... → Block₄₈ → FinalLayer`
- Each block follows:
    `x → Linear → ReLU → Linear → x + residual`

    
---

### 3. Ordering (Permutation Recovery)

Once blocks are reconstructed, the correct ordering must be found.

#### Initialization

A heuristic initialization is used based on:

- Frobenius norm of output weights:
  \[
  \|W_{out}\|_F
  \]

Sorting blocks by increasing norm provides a reasonable starting point, consistent with observations that residual magnitude tends to increase with depth.

---

#### Optimization

The ordering is refined using **swap-based local search (hill climbing)**:

- Iterate over adjacent block pairs
- Swap if it reduces MSE
- Repeat forward and backward passes until convergence

This corresponds to the **bubble repair step** described in the paper, which converges to zero MSE efficiently.

---

### 4. Evaluation

The reconstructed model is evaluated using Mean Squared Error:

\[
L(\sigma) = \frac{1}{N} \sum (f_\sigma(x_i) - \hat{y}_i)^2
\]

The correct permutation achieves near-zero error (up to floating-point precision).

---

## What I implemented

- Data loading from `historical_data.csv`
- Weight loading and classification into:
  - input projections `(96, 48)`
  - output projections `(48, 96)`
  - final layer `(1, 48)`
- Pairwise similarity computation using normalized trace ratio
- Optimal matching using Hungarian algorithm
- Residual network reconstruction
- Forward evaluation using PyTorch
- Initialization via weight norm sorting
- Ordering refinement using swap-based local search (hill climbing)

---

## Files

- `README.md` — project documentation  
- `main.ipynb` — full pipeline (pairing, reconstruction, optimization)  
- `data/historical_data.csv` — dataset  
- `pieces/piece_*.pth` — model fragments  
- `.gitignore` — excludes `venv/`  

---

## Requirements

- Python 3.10+
- PyTorch
- NumPy
- pandas
- matplotlib
- scipy

---

## Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install torch numpy pandas matplotlib scipy
```

---

## Usage

Open `main.ipynb` in Jupyter Notebook or VS Code and run the cells in order:

1. Load the dataset and pieces  
2. Compute similarity and solve the assignment  
3. Reconstruct the residual network  
4. Evaluate MSE and optimize ordering  

---

## Notes

- The problem is a combination of **bipartite matching** and **permutation optimization**  
- Residual blocks are approximately commutative, which allows local search to converge effectively  
- The ordering landscape is smooth enough for hill climbing to reach the global optimum  
- The solution does not require brute force due to strong structural signals in trained networks  

---

## Links

- Problem Statement: https://huggingface.co/spaces/jane-street/droppedaneuralnet  

---

## Credits

- Jane Street for the puzzle and dataset  
- Based on the paper: [I Dropped a Neural Net](https://arxiv.org/abs/2602.19845)
- Hungarian algorithm implementation from SciPy  