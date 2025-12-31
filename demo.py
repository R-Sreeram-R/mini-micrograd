#/usr/bin/env python3
"""
Test micrograd against PyTorch to verify correctness.
"""

import sys
sys.path.insert(0, '.')

from micrograd.engine import Value
import torch


def test_basic_operations():
    """Test basic operations against PyTorch."""
    print("TEST 1: Basic Operations (a * b + c)")
    print("-" * 100)
    
    # Micrograd
    a = Value(2.0)
    b = Value(-3.0)
    c = Value(10.0)
    d = a * b + c
    d.backward()
    
    # PyTorch
    a_torch = torch.tensor(2.0, requires_grad=True)
    b_torch = torch.tensor(-3.0, requires_grad=True)
    c_torch = torch.tensor(10.0, requires_grad=True)
    d_torch = a_torch * b_torch + c_torch
    d_torch.backward()
    
    # Compare
    print(f"  Output: micrograd={d.data:.6f}, torch={d_torch.item():.6f}")
    print(f"  da: micrograd={a.grad:.6f}, torch={a_torch.grad.item():.6f}")
    print(f"  db: micrograd={b.grad:.6f}, torch={b_torch.grad.item():.6f}")
    print(f"  dc: micrograd={c.grad:.6f}, torch={c_torch.grad.item():.6f}")
    
    assert abs(d.data - d_torch.item()) < 1e-6, "Output mismatch"
    assert abs(a.grad - a_torch.grad.item()) < 1e-6, "Gradient da mismatch"
    assert abs(b.grad - b_torch.grad.item()) < 1e-6, "Gradient db mismatch"
    assert abs(c.grad - c_torch.grad.item()) < 1e-6, "Gradient dc mismatch"
    
    print("PASSED\n")


def test_power_and_division():
    """Test power and division operations."""
    print("TEST 2: Power & Division (x^2 / y)")
    print("-" * 100)
    
    # Micrograd
    x = Value(3.0)
    y = Value(2.0)
    z = x**2 / y
    z.backward()
    
    # PyTorch
    x_torch = torch.tensor(3.0, requires_grad=True)
    y_torch = torch.tensor(2.0, requires_grad=True)
    z_torch = x_torch**2 / y_torch
    z_torch.backward()
    
    print(f"  Output: micrograd={z.data:.6f}, torch={z_torch.item():.6f}")
    print(f"  dx: micrograd={x.grad:.6f}, torch={x_torch.grad.item():.6f}")
    print(f"  dy: micrograd={y.grad:.6f}, torch={y_torch.grad.item():.6f}")
    
    assert abs(z.data - z_torch.item()) < 1e-6, "Output mismatch"
    assert abs(x.grad - x_torch.grad.item()) < 1e-6, "Gradient dx mismatch"
    assert abs(y.grad - y_torch.grad.item()) < 1e-6, "Gradient dy mismatch"
    
    print("PASSED\n")


def test_tanh():
    """Test tanh activation function."""
    print("TEST 3: Tanh Activation")
    print("-" * 100)
    
    # Micrograd
    x = Value(0.5)
    y = x.tanh()
    y.backward()
    
    # PyTorch
    x_torch = torch.tensor(0.5, requires_grad=True)
    y_torch = torch.tanh(x_torch)
    y_torch.backward()
    
    print(f"  Output: micrograd={y.data:.6f}, torch={y_torch.item():.6f}")
    print(f"  dx: micrograd={x.grad:.6f}, torch={x_torch.grad.item():.6f}")
    
    assert abs(y.data - y_torch.item()) < 1e-6, "Output mismatch"
    assert abs(x.grad - x_torch.grad.item()) < 1e-6, "Gradient dx mismatch"
    
    print("PASSED\n")


def test_relu():
    """Test ReLU activation function."""
    print("TEST 4: ReLU Activation")
    print("-" * 100)
    
    # Test with positive input
    x1 = Value(2.0)
    y1 = x1.relu()
    y1.backward()
    
    x1_torch = torch.tensor(2.0, requires_grad=True)
    y1_torch = torch.relu(x1_torch)
    y1_torch.backward()
    
    print(f"  Positive input:")
    print(f"    Output: micrograd={y1.data:.6f}, torch={y1_torch.item():.6f}")
    print(f"    dx: micrograd={x1.grad:.6f}, torch={x1_torch.grad.item():.6f}")
    
    assert abs(y1.data - y1_torch.item()) < 1e-6, "Output mismatch"
    assert abs(x1.grad - x1_torch.grad.item()) < 1e-6, "Gradient dx mismatch"
    
    # Test with negative input now
    x2 = Value(-1.5)
    y2 = x2.relu()
    y2.backward()
    
    x2_torch = torch.tensor(-1.5, requires_grad=True)
    y2_torch = torch.relu(x2_torch)
    y2_torch.backward()
    
    print(f"  Negative input:")
    print(f"    Output: micrograd={y2.data:.6f}, torch={y2_torch.item():.6f}")
    print(f"    dx: micrograd={x2.grad:.6f}, torch={x2_torch.grad.item():.6f}")
    
    assert abs(y2.data - y2_torch.item()) < 1e-6, "Output mismatch"
    assert abs(x2.grad - x2_torch.grad.item()) < 1e-6, "Gradient dx mismatch"
    
    print("PASSED\n")


def test_complex_expression():
    """Test a more complex expression."""
    print("TEST 5: Complex Expression")
    print("-" * 100)
    
    # Micrograd: (a*b + c)**2 - d
    a = Value(2.0)
    b = Value(-3.0)
    c = Value(10.0)
    d = Value(5.0)
    e = (a * b + c)**2 - d
    e.backward()
    
    # PyTorch
    a_torch = torch.tensor(2.0, requires_grad=True)
    b_torch = torch.tensor(-3.0, requires_grad=True)
    c_torch = torch.tensor(10.0, requires_grad=True)
    d_torch = torch.tensor(5.0, requires_grad=True)
    e_torch = (a_torch * b_torch + c_torch)**2 - d_torch
    e_torch.backward()
    
    print(f"  Expression: (a*b + c)^2 - d")
    print(f"  Output: micrograd={e.data:.6f}, torch={e_torch.item():.6f}")
    print(f"  da: micrograd={a.grad:.6f}, torch={a_torch.grad.item():.6f}")
    print(f"  db: micrograd={b.grad:.6f}, torch={b_torch.grad.item():.6f}")
    print(f"  dc: micrograd={c.grad:.6f}, torch={c_torch.grad.item():.6f}")
    print(f"  dd: micrograd={d.grad:.6f}, torch={d_torch.grad.item():.6f}")
    
    assert abs(e.data - e_torch.item()) < 1e-6, "Output mismatch"
    assert abs(a.grad - a_torch.grad.item()) < 1e-6, "Gradient da mismatch"
    assert abs(b.grad - b_torch.grad.item()) < 1e-6, "Gradient db mismatch"
    assert abs(c.grad - c_torch.grad.item()) < 1e-6, "Gradient dc mismatch"
    assert abs(d.grad - d_torch.grad.item()) < 1e-6, "Gradient dd mismatch"
    
    print("PASSED\n")


def test_neuron_like():
    """Test a neuron-like computation."""
    print("TEST 6: Neuron-like Computation")
    print("-" * 100)
    
    # Micrograd: tanh(x1*w1 + x2*w2 + b)
    x1 = Value(2.0)
    x2 = Value(3.0)
    w1 = Value(-0.5)
    w2 = Value(0.8)
    b = Value(1.2)
    n = (x1*w1 + x2*w2 + b).tanh()
    n.backward()
    
    # PyTorch
    x1_torch = torch.tensor(2.0, requires_grad=True)
    x2_torch = torch.tensor(3.0, requires_grad=True)
    w1_torch = torch.tensor(-0.5, requires_grad=True)
    w2_torch = torch.tensor(0.8, requires_grad=True)
    b_torch = torch.tensor(1.2, requires_grad=True)
    n_torch = torch.tanh(x1_torch*w1_torch + x2_torch*w2_torch + b_torch)
    n_torch.backward()
    
    print(f"  Expression: tanh(x1*w1 + x2*w2 + b)")
    print(f"  Output: micrograd={n.data:.6f}, torch={n_torch.item():.6f}")
    print(f"  dw1: micrograd={w1.grad:.6f}, torch={w1_torch.grad.item():.6f}")
    print(f"  dw2: micrograd={w2.grad:.6f}, torch={w2_torch.grad.item():.6f}")
    print(f"  db: micrograd={b.grad:.6f}, torch={b_torch.grad.item():.6f}")
    
    assert abs(n.data - n_torch.item()) < 1e-6, "Output mismatch"
    assert abs(w1.grad - w1_torch.grad.item()) < 1e-6, "Gradient dw1 mismatch"
    assert abs(w2.grad - w2_torch.grad.item()) < 1e-6, "Gradient dw2 mismatch"
    assert abs(b.grad - b_torch.grad.item()) < 1e-6, "Gradient db mismatch"
    
    print("PASSED\n")


def main():
    """Run all tests."""

    # fancy box

    print("\n")
    print("╔" + "=" * 58 + "╗")
    print("║" + " " * 8 + "MICROGRAD vs PyTorch Verification" + " " * 17 + "║")
    print("╚" + "=" * 58 + "╝")
    print()
    
    try:
        test_basic_operations()
        test_power_and_division()
        test_tanh()
        test_relu()
        test_complex_expression()
        test_neuron_like()
        
        print("=" * 100)
        print("=" * 100)
        print("\nMicrograd gradients match PyTorch")
        print()
        
    except AssertionError as e:
        print(f"\n✗ TEST FAILED: {e}\n")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ ERROR: {e}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()