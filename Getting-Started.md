# Getting Started

To use the package

```julia
using FactorizationMachines
```

To train a factorization machine, we require two pieces of data. A sparse matrix of feature vectors `X` where the feature vectors are columns and a vector of labels `y` for the corresponding feature vectors.

```julia
X_train::SparseMatrixCSC{Float64, Int64} = sparse([1. 0.; 0. 1.])
y_train::Vector{Float64} = [1. 2.]
fm = fmTrain(X_train, y_train)
```

To make predictions

```julia
X_test = sparse([1. 0.; 0. 1.])
predict(fm, X_test)
```

# Tasks

There are three tasks supported by Factorization Machines that can be selected during training through the `task` argument.

- `:regression` Predicting a real value
- `:classification` Predicting a real value between `[0, 1]`
- `:ranking` Predicting that `x > y` (TODO)

For example, to train a classifier:

```julia
fm = fmTrain(X, y, task = :classification)
```

# Learning Methods

The following learning algorithms are supported

- `:sgd` Stochastic Gradient Descent

Learning algorithms to implement:

- `:als` Alternating Least-Squares
- `:mcmc` Markov Chain Monte Carlo Inference
- `:bpr` Bayesian Personalized Ranking for ranking tasks
