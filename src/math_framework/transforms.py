"""Custom Discrete Fourier Transform (Cooley-Tukey FFT) module built from scratch.

Implements iterative radix-2 Cooley-Tukey 1D and 2D Fast Fourier Transforms,
inverse transforms, frequency-grid generators, and quadrant/half-axis shifting
operations operating on :class:`~src.math_framework.linear_algebra.Vector` and
:class:`~src.math_framework.linear_algebra.Matrix` objects.
"""

from __future__ import annotations

import math
from typing import List, Tuple

from src.math_framework.complex_numbers import Complex, validate_real_number
from src.math_framework.linear_algebra import Matrix, Vector, validate_positive_int


def is_power_of_two(n: int) -> bool:
    """Checks whether ``n`` is a positive integer power of two.

    Args:
        n: Candidate integer.

    Returns:
        ``True`` if ``n >= 1`` and ``n == 2^k`` for some integer ``k >= 0``.

    Raises:
        TypeError: If ``n`` is a boolean or not an ``int``.
    """
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"n must be an int, got {type(n).__name__}.")
    return n > 0 and (n & (n - 1)) == 0


def _to_complex_pairs(vec: Vector) -> List[Tuple[float, float]]:
    """Converts a Vector of floats or Complex values into ``(real, imag)`` float pairs."""
    pairs: List[Tuple[float, float]] = []
    for item in vec:
        if isinstance(item, Complex):
            pairs.append((item.real, item.imag))
        else:
            pairs.append((float(item), 0.0))
    return pairs


def _fft_radix2_raw(pairs: List[Tuple[float, float]], inverse: bool = False) -> List[Tuple[float, float]]:
    """Executes iterative radix-2 Cooley-Tukey FFT on raw ``(re, im)`` pairs."""
    n = len(pairs)
    if n == 1:
        return list(pairs)

    # Bit-reversal permutation
    re = [0.0] * n
    im = [0.0] * n
    bits = n.bit_length() - 1
    for i in range(n):
        rev = 0
        x = i
        for _ in range(bits):
            rev = (rev << 1) | (x & 1)
            x >>= 1
        re[rev], im[rev] = pairs[i]

    sign = 1.0 if inverse else -1.0
    size = 2
    while size <= n:
        half = size // 2
        angle_step = sign * (2.0 * math.pi / size)
        w_step_re = math.cos(angle_step)
        w_step_im = math.sin(angle_step)

        for start in range(0, n, size):
            w_re = 1.0
            w_im = 0.0
            for j in range(half):
                even_idx = start + j
                odd_idx = even_idx + half

                odd_re = re[odd_idx]
                odd_im = im[odd_idx]
                t_re = w_re * odd_re - w_im * odd_im
                t_im = w_re * odd_im + w_im * odd_re

                u_re = re[even_idx]
                u_im = im[even_idx]
                re[even_idx] = u_re + t_re
                im[even_idx] = u_im + t_im
                re[odd_idx] = u_re - t_re
                im[odd_idx] = u_im - t_im

                next_w_re = w_re * w_step_re - w_im * w_step_im
                w_im = w_re * w_step_im + w_im * w_step_re
                w_re = next_w_re
        size <<= 1

    if inverse:
        inv_n = 1.0 / float(n)
        return [(re[i] * inv_n, im[i] * inv_n) for i in range(n)]
    return [(re[i], im[i]) for i in range(n)]


def fft_1d(signal: Vector) -> Vector:
    """Computes the 1D Discrete Fourier Transform via Cooley-Tukey radix-2 FFT.

    Args:
        signal: Input :class:`Vector` whose length is a positive power of two.

    Returns:
        :class:`Vector` of :class:`Complex` frequency bins.

    Raises:
        TypeError: If ``signal`` is not a :class:`Vector`.
        ValueError: If ``len(signal)`` is not a power of two.
    """
    if not isinstance(signal, Vector):
        raise TypeError(f"fft_1d requires a Vector, got {type(signal).__name__}.")
    if not is_power_of_two(len(signal)):
        raise ValueError(f"fft_1d requires a power-of-two length, got {len(signal)}.")
    out_pairs = _fft_radix2_raw(_to_complex_pairs(signal), inverse=False)
    return Vector([Complex(r, im) for r, im in out_pairs])


def ifft_1d(spectrum: Vector) -> Vector:
    """Computes the 1D Inverse Discrete Fourier Transform via Cooley-Tukey radix-2 FFT.

    Args:
        spectrum: Frequency-domain :class:`Vector` whose length is a positive power of two.

    Returns:
        Spatial/time-domain :class:`Vector` of :class:`Complex` values.

    Raises:
        TypeError: If ``spectrum`` is not a :class:`Vector`.
        ValueError: If ``len(spectrum)`` is not a power of two.
    """
    if not isinstance(spectrum, Vector):
        raise TypeError(f"ifft_1d requires a Vector, got {type(spectrum).__name__}.")
    if not is_power_of_two(len(spectrum)):
        raise ValueError(f"ifft_1d requires a power-of-two length, got {len(spectrum)}.")
    out_pairs = _fft_radix2_raw(_to_complex_pairs(spectrum), inverse=True)
    return Vector([Complex(r, im) for r, im in out_pairs])


def _fft_2d_core(field: Matrix, inverse: bool) -> Matrix:
    """Shared row-column 2D radix-2 FFT/IFFT routine."""
    if not isinstance(field, Matrix):
        op_name = "ifft_2d" if inverse else "fft_2d"
        raise TypeError(f"{op_name} requires a Matrix, got {type(field).__name__}.")
    if not is_power_of_two(field.rows) or not is_power_of_two(field.cols):
        raise ValueError(
            f"2D radix-2 FFT requires power-of-two dimensions, got shape {field.shape}."
        )

    # Transform each row
    row_transformed: List[List[Tuple[float, float]]] = []
    for r in range(field.rows):
        row_pairs = _to_complex_pairs(field.row(r))
        row_transformed.append(_fft_radix2_raw(row_pairs, inverse=inverse))

    # Transform each column
    cols_out: List[List[Tuple[float, float]]] = [[(0.0, 0.0)] * field.cols for _ in range(field.rows)]
    for c in range(field.cols):
        col_pairs = [row_transformed[r][c] for r in range(field.rows)]
        col_fft = _fft_radix2_raw(col_pairs, inverse=inverse)
        for r in range(field.rows):
            cols_out[r][c] = col_fft[r]

    return Matrix([[Complex(re, im) for re, im in row] for row in cols_out])


def fft_2d(field: Matrix) -> Matrix:
    """Computes the 2D Discrete Fourier Transform via separable 1D radix-2 FFTs.

    Args:
        field: Input :class:`Matrix` with power-of-two dimensions ``(rows, cols)``.

    Returns:
        Complex-valued :class:`Matrix` of 2D Fourier coefficients.

    Raises:
        TypeError: If ``field`` is not a :class:`Matrix`.
        ValueError: If rows or cols are not powers of two.
    """
    return _fft_2d_core(field, inverse=False)


def ifft_2d(spectrum: Matrix) -> Matrix:
    """Computes the 2D Inverse Discrete Fourier Transform via separable 1D IFFTs.

    Args:
        spectrum: Frequency-domain :class:`Matrix` with power-of-two dimensions.

    Returns:
        Spatial-domain :class:`Matrix` of :class:`Complex` values.

    Raises:
        TypeError: If ``spectrum`` is not a :class:`Matrix`.
        ValueError: If rows or cols are not powers of two.
    """
    return _fft_2d_core(spectrum, inverse=True)


def fftshift_1d(vec: Vector) -> Vector:
    """Shifts the zero-frequency component to the center of a 1D Vector.

    Args:
        vec: Input :class:`Vector`.

    Returns:
        Shifted :class:`Vector`.

    Raises:
        TypeError: If ``vec`` is not a :class:`Vector`.
    """
    if not isinstance(vec, Vector):
        raise TypeError(f"fftshift_1d requires a Vector, got {type(vec).__name__}.")
    items = vec.to_list()
    pivot = (len(items) + 1) // 2
    return Vector(items[pivot:] + items[:pivot])


def ifftshift_1d(vec: Vector) -> Vector:
    """Inverts :func:`fftshift_1d`, moving the center element back to index 0.

    Args:
        vec: Centered :class:`Vector`.

    Returns:
        Unshifted :class:`Vector`.

    Raises:
        TypeError: If ``vec`` is not a :class:`Vector`.
    """
    if not isinstance(vec, Vector):
        raise TypeError(f"ifftshift_1d requires a Vector, got {type(vec).__name__}.")
    items = vec.to_list()
    pivot = len(items) // 2
    return Vector(items[pivot:] + items[:pivot])


def fftshift_2d(mat: Matrix) -> Matrix:
    """Shifts the zero-frequency quadrant to the center of a 2D Matrix."""
    if not isinstance(mat, Matrix):
        raise TypeError(f"fftshift_2d requires a Matrix, got {type(mat).__name__}.")
    rows_data = mat.to_list()
    r_piv = (len(rows_data) + 1) // 2
    c_piv = (mat.cols + 1) // 2
    shifted_rows = rows_data[r_piv:] + rows_data[:r_piv]
    return Matrix([row[c_piv:] + row[:c_piv] for row in shifted_rows])


def ifftshift_2d(mat: Matrix) -> Matrix:
    """Inverts :func:`fftshift_2d` along both matrix axes."""
    if not isinstance(mat, Matrix):
        raise TypeError(f"ifftshift_2d requires a Matrix, got {type(mat).__name__}.")
    rows_data = mat.to_list()
    r_piv = len(rows_data) // 2
    c_piv = mat.cols // 2
    shifted_rows = rows_data[r_piv:] + rows_data[:r_piv]
    return Matrix([row[c_piv:] + row[:c_piv] for row in shifted_rows])


def fftfreq(n: int, sample_spacing: float = 1.0) -> Vector:
    """Returns Discrete Fourier Transform sample frequencies in cycles per unit spacing.

    Matches standard DFT ordering:
    ``[0, 1, ..., (n-1)//2, -(n//2), ..., -1] / (sample_spacing * n)``.

    Args:
        n: Window length (positive integer).
        sample_spacing: Positive sample spacing ``d``.

    Returns:
        Real :class:`Vector` of length ``n`` containing DFT sample frequencies.

    Raises:
        TypeError: If ``n`` is not an int or ``sample_spacing`` is not real.
        ValueError: If ``n <= 0`` or ``sample_spacing <= 0``.
    """
    length = validate_positive_int(n, "n")
    d = validate_real_number(sample_spacing, "sample_spacing")
    if d <= 0.0:
        raise ValueError(f"sample_spacing must be strictly positive, got {d}.")

    scale = 1.0 / (d * float(length))
    half = (length - 1) // 2 + 1
    freqs = [float(i) * scale for i in range(half)] + [
        float(i - length) * scale for i in range(half, length)
    ]
    return Vector(freqs)
