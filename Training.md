Basic training requires a sparse matrix of feature vectors as columns per data point `X` and a corresponding label vector `y`.

```julia
using FactorizationMachines

T = [
5           1 0     1 0 0 0    1 0 0        12.5;
5           1 0     0 1 0 0    1 0 0        20;
4           1 0     0 0 1 0    1 0 0        78;
1           0 1     1 0 0 0    0 0 1        12.5;
1           0 1     0 1 0 0    0 0 1        20;
]

X = sparse(T[:,2:end])'
y = T[:,1]

fm = train(X, y)
```

Various options may be supplied as keyword arguments to configure components such as the `method` for learning, the `evaluator` for determining model fit, the `model_params` for model initialization, and the `task_params` for selecting a type of machine learning task. If no components are specified explicitly, defaults are implicitly assumed as follows:

```julia
fm = train(X, y,
        method       = Methods.sgd(alpha = 0.01, num_epochs = UInt(100), reg0 = .0, regv = .0, regw = .0),
        evaluator    = Evaluators.rmse(),
        task_params  = Tasks.regression(),
        model_params = Models.gauss(k0 = true, k1 = true, num_factors = 8, mean = .0, stddev = .01)
```

Each component has several variations in their corresponding modules: `Methods`, `Evaluators`, `Models`, and `Tasks`.

## Methods

The `Methods` module contains a single method for learning: 

- `Methods.sgd` for stochastic gradient descent

```julia
fm = train(X, y, method = Methods.sgd(alpha = 0.01, num_epochs = 100)
```

## Evaluators

The `Evaluators` module contains two evaluation types:

- `Evaluators.rmse` for using RMSE in evaluations
- `Evaluators.heaviside` for using the heaviside function for evaluations

## Models

The `Models` module contains a single instance for model initialization:

- `Models.gauss` Factors are initialized from a multivariate normal distribution

## Tasks

The `Tasks` module contains two types of tasks:

- `Tasks.regression` Specifies a regression task
- `Tasks.classification` Specifies a classification task