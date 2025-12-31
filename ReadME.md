# Mini Micrograd

A minimal autograd engine implementing backpropagation. Verified against PyTorch.
Use python 3.10 for compatibility.  

## Install

```bash
pip install -r requirements.txt
```

## Run

```bash
python demo.py
```

## Expected Output

```


╔==========================================================╗
║        MICROGRAD vs PyTorch Verification                 ║
╚==========================================================╝

TEST 1: Basic Operations (a * b + c)
----------------------------------------------------------------------------------------------------
  Output: micrograd=4.000000, torch=4.000000
  da: micrograd=-3.000000, torch=-3.000000
  db: micrograd=2.000000, torch=2.000000
  dc: micrograd=1.000000, torch=1.000000
PASSED

TEST 2: Power & Division (x^2 / y)
----------------------------------------------------------------------------------------------------
  Output: micrograd=4.500000, torch=4.500000
  dx: micrograd=3.000000, torch=3.000000
  dy: micrograd=-2.250000, torch=-2.250000
PASSED

TEST 3: Tanh Activation
----------------------------------------------------------------------------------------------------
  Output: micrograd=0.462117, torch=0.462117
  dx: micrograd=0.786448, torch=0.786448
PASSED

TEST 4: ReLU Activation
----------------------------------------------------------------------------------------------------
  Positive input:
    Output: micrograd=2.000000, torch=2.000000
    dx: micrograd=1.000000, torch=1.000000
  Negative input:
    Output: micrograd=0.000000, torch=0.000000
    dx: micrograd=0.000000, torch=0.000000
PASSED

TEST 5: Complex Expression
----------------------------------------------------------------------------------------------------
  Expression: (a*b + c)^2 - d
  Output: micrograd=11.000000, torch=11.000000
  da: micrograd=-24.000000, torch=-24.000000
  db: micrograd=16.000000, torch=16.000000
  dc: micrograd=8.000000, torch=8.000000
  dd: micrograd=-1.000000, torch=-1.000000
PASSED

TEST 6: Neuron-like Computation
----------------------------------------------------------------------------------------------------
  Expression: tanh(x1*w1 + x2*w2 + b)
  Output: micrograd=0.989027, torch=0.989027
  dw1: micrograd=0.043650, torch=0.043650
  dw2: micrograd=0.065474, torch=0.065475
  db: micrograd=0.021825, torch=0.021825
PASSED

====================================================================================================
====================================================================================================

Micrograd gradients match PyTorch
```