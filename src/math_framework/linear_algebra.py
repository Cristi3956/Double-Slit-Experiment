"""Custom linear algebra module (vectors and matrices) built from scratch.

Provides :class:`Vector` and :class:`Matrix` classes supporting both real
scalars and :class:`~src.math_framework.complex_numbers.Complex` numbers,
meshgrid generation, outer products, matrix multiplication, transposes,
norms, submatrix cropping, and bilinear resampling.
"""

from __future__ import annotations

import math
from typing import Iterable, Iterator, List, Sequence, Tuple, Union

from src.math_framework.complex_numbers import Complex, validate_real_number

Scalar = Union[float, Complex]
ScalarInput = Union[int, float, Complex]


def validate_scalar(value: object, name: str = "element") -> Scalar:
    """Validates a real or Complex scalar element.

    Args:
        value: Candidate scalar (``int``, ``float``, or ``Complex``).
        name: Name used in error messages.

    Returns:
        Validated ``float`` or :class:`Complex`.

    Raises:
        TypeError: If ``value`` is not a real number or ``Complex``.
        ValueError: If ``value`` is NaN or infinite.
    """
    if isinstance(value, Complex):
        return value
    return validate_real_number(value, name)


def validate_positive_int(value: object, name: str = "size") -> int:
    """Validates that an argument is a strictly positive integer (not bool).

    Args:
        value: Candidate integer.
        name: Parameter name used in error messages.

    Returns:
        Validated positive ``int``.

    Raises:
        TypeError: If ``value`` is a bool or not an ``int``.
        ValueError: If ``value <= 0``.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    if value <= 0:
        raise ValueError(f"{name} must be strictly positive, got {value}.")
    return value


def _abs_sq(val: Scalar) -> float:
    """Computes squared magnitude |val|^2 for a real or Complex scalar."""
    if isinstance(val, Complex):
        return val.magnitude_squared()
    return val * val


def _to_real(val: Scalar, context: str) -> float:
    """Ensures a scalar is real (or has zero imaginary part) and returns float."""
    if isinstance(val, Complex):
        if val.imag != 0.0:
            raise ValueError(f"{context} requires real-valued elements, found Complex with imag={val.imag}.")
        return val.real
    return val


class Vector:
    """1D mathematical vector supporting real and Complex entries."""

    def __init__(self, data: Sequence[ScalarInput]) -> None:
        """Initializes a Vector from a non-empty sequence of numbers.

        Args:
            data: Non-empty sequence of ``int``, ``float``, or ``Complex``.

        Raises:
            TypeError: If ``data`` is not iterable/sequence or contains invalid types.
            ValueError: If ``data`` is empty or contains NaN/Inf.
        """
        if isinstance(data, (str, bytes)) or not isinstance(data, Iterable):
            raise TypeError("Vector data must be a sequence of real or Complex scalars.")
        items = [validate_scalar(x, "vector element") for x in data]
        if not items:
            raise ValueError("Vector cannot be empty.")
        self._data: List[Scalar] = items

    @classmethod
    def zeros(cls, length: int) -> Vector:
        """Creates a zero-initialized Vector of given length.

        Args:
            length: Number of elements (``> 0``).

        Returns:
            Zero-filled :class:`Vector`.
        """
        n = validate_positive_int(length, "length")
        return cls([0.0] * n)

    @classmethod
    def ones(cls, length: int) -> Vector:
        """Creates a Vector filled with ``1.0`` of given length.

        Args:
            length: Number of elements (``> 0``).

        Returns:
            Ones-filled :class:`Vector`.
        """
        n = validate_positive_int(length, "length")
        return cls([1.0] * n)

    @classmethod
    def linspace(cls, start: Union[int, float], stop: Union[int, float], num: int) -> Vector:
        """Generates ``num`` evenly spaced real values from ``start`` to ``stop``.

        Args:
            start: Starting endpoint.
            stop: Ending endpoint (inclusive when ``num > 1``).
            num: Number of points to generate (``>= 1``).

        Returns:
            Evenly spaced :class:`Vector`.
        """
        s = validate_real_number(start, "start")
        e = validate_real_number(stop, "stop")
        n = validate_positive_int(num, "num")
        if n == 1:
            return cls([s])
        step = (e - s) / float(n - 1)
        return cls([s + i * step for i in range(n)])

    def __len__(self) -> int:
        """Returns the number of components in the vector."""
        return len(self._data)

    def __getitem__(self, index: int) -> Scalar:
        """Returns the element at ``index``."""
        return self._data[index]

    def __iter__(self) -> Iterator[Scalar]:
        """Iterates over vector elements."""
        return iter(self._data)

    def to_list(self) -> List[Scalar]:
        """Returns a shallow copy of the underlying element list."""
        return list(self._data)

    def to_real_list(self) -> List[float]:
        """Returns elements as Python floats, raising ValueError if imaginary parts exist."""
        return [_to_real(x, "to_real_list") for x in self._data]

    def _check_same_length(self, other: object, op_name: str) -> Vector:
        """Validates that ``other`` is a Vector of matching dimension."""
        if not isinstance(other, Vector):
            raise TypeError(f"{op_name} requires a Vector, got {type(other).__name__}.")
        if len(self._data) != len(other._data):
            raise ValueError(f"Vector dimension mismatch for {op_name}: {len(self._data)} vs {len(other._data)}.")
        return other

    def __add__(self, other: object) -> Vector:
        """Adds two vectors of equal dimension."""
        rhs = self._check_same_length(other, "addition")
        return Vector([a + b for a, b in zip(self._data, rhs._data)])

    def __sub__(self, other: object) -> Vector:
        """Subtracts two vectors of equal dimension."""
        rhs = self._check_same_length(other, "subtraction")
        return Vector([a - b for a, b in zip(self._data, rhs._data)])

    def __neg__(self) -> Vector:
        """Returns the negated vector ``-self``."""
        return Vector([-x for x in self._data])

    def __mul__(self, other: object) -> Vector:
        """Scales by a scalar or performs elementwise Hadamard product with a Vector."""
        if isinstance(other, Vector):
            rhs = self._check_same_length(other, "elementwise multiplication")
            return Vector([a * b for a, b in zip(self._data, rhs._data)])
        s = validate_scalar(other, "scalar")
        return Vector([x * s for x in self._data])

    def __rmul__(self, other: object) -> Vector:
        """Supports ``scalar * Vector``."""
        s = validate_scalar(other, "scalar")
        return Vector([s * x for x in self._data])

    def __truediv__(self, scalar: object) -> Vector:
        """Divides every element by a non-zero real or Complex scalar.

        Raises:
            ZeroDivisionError: If ``scalar`` is zero.
        """
        s = validate_scalar(scalar, "scalar")
        if s == 0.0:
            raise ZeroDivisionError("Cannot divide Vector by zero.")
        return Vector([x / s for x in self._data])

    def dot(self, other: Vector) -> Scalar:
        """Computes the algebraic dot product ``sum(a_i * b_i)``."""
        rhs = self._check_same_length(other, "dot product")
        acc: Scalar = 0.0
        for a, b in zip(self._data, rhs._data):
            acc = acc + (a * b)
        return acc

    def norm(self) -> float:
        """Computes the Euclidean L2 norm ``sqrt(sum(|x_i|^2))``."""
        return math.sqrt(sum(_abs_sq(x) for x in self._data))

    def abs_squared(self) -> Vector:
        """Returns a real Vector containing ``|x_i|^2`` for each element."""
        return Vector([_abs_sq(x) for x in self._data])

    def sum(self) -> Scalar:
        """Returns the sum of all elements in the vector."""
        acc: Scalar = 0.0
        for x in self._data:
            acc = acc + x
        return acc

    def min(self) -> float:
        """Returns the minimum value of a real-valued Vector."""
        return min(self.to_real_list())

    def max(self) -> float:
        """Returns the maximum value of a real-valued Vector."""
        return max(self.to_real_list())

    def normalized_l2(self) -> Vector:
        """Returns a unit L2-norm copy of this vector (or zero vector if norm == 0)."""
        nrm = self.norm()
        if nrm == 0.0:
            return Vector.zeros(len(self._data))
        return self / nrm

    def normalized_peak(self) -> Vector:
        """Normalizes a real non-negative vector so its maximum equals 1.0."""
        vals = self.to_real_list()
        peak = max(vals)
        if peak <= 0.0:
            return Vector([0.0] * len(vals))
        return Vector([v / peak for v in vals])

    def outer(self, other: Vector) -> Matrix:
        """Computes the outer product matrix ``M[i, j] = self[i] * other[j]``.

        Args:
            other: Column vector of length ``N``.

        Returns:
            ``len(self) x len(other)`` :class:`Matrix`.

        Raises:
            TypeError: If ``other`` is not a :class:`Vector`.
        """
        if not isinstance(other, Vector):
            raise TypeError(f"outer product requires a Vector, got {type(other).__name__}.")
        rows_data = [[a * b for b in other._data] for a in self._data]
        return Matrix(rows_data)

    def __eq__(self, other: object) -> bool:
        """Checks elementwise equality with another Vector."""
        if not isinstance(other, Vector):
            return False
        return self._data == other._data

    def __repr__(self) -> str:
        """Returns developer string representation."""
        return f"Vector(len={len(self._data)}, data={self._data!r})"


class Matrix:
    """2D mathematical matrix supporting real and Complex entries."""

    def __init__(self, rows: Sequence[Sequence[ScalarInput]]) -> None:
        """Initializes a Matrix from a non-empty rectangular 2D sequence.

        Args:
            rows: Non-empty sequence of non-empty rows of uniform length.

        Raises:
            TypeError: If ``rows`` is not a valid 2D sequence or contains bad scalar types.
            ValueError: If matrix is empty, has empty rows, or has ragged row lengths.
        """
        if isinstance(rows, (str, bytes)) or not isinstance(rows, Iterable):
            raise TypeError("Matrix data must be a 2D sequence of rows.")
        parsed_rows: List[List[Scalar]] = []
        expected_cols: int = -1
        for r in rows:
            if isinstance(r, (str, bytes)) or not isinstance(r, Iterable):
                raise TypeError("Each Matrix row must be a sequence of scalars.")
            row_vals = [validate_scalar(x, "matrix element") for x in r]
            if not row_vals:
                raise ValueError("Matrix rows cannot be empty.")
            if expected_cols == -1:
                expected_cols = len(row_vals)
            elif len(row_vals) != expected_cols:
                raise ValueError(
                    f"Matrix must be rectangular: expected {expected_cols} columns, got {len(row_vals)}."
                )
            parsed_rows.append(row_vals)
        if not parsed_rows:
            raise ValueError("Matrix cannot be empty.")
        self._rows: int = len(parsed_rows)
        self._cols: int = expected_cols
        self._data: List[List[Scalar]] = parsed_rows

    @classmethod
    def zeros(cls, rows: int, cols: int) -> Matrix:
        """Creates a ``rows x cols`` zero-filled Matrix."""
        r = validate_positive_int(rows, "rows")
        c = validate_positive_int(cols, "cols")
        return cls([[0.0] * c for _ in range(r)])

    @classmethod
    def ones(cls, rows: int, cols: int) -> Matrix:
        """Creates a ``rows x cols`` ones-filled Matrix."""
        r = validate_positive_int(rows, "rows")
        c = validate_positive_int(cols, "cols")
        return cls([[1.0] * c for _ in range(r)])

    @classmethod
    def identity(cls, size: int) -> Matrix:
        """Creates a ``size x size`` identity Matrix."""
        n = validate_positive_int(size, "size")
        data = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        return cls(data)

    @classmethod
    def meshgrid(cls, x_coords: Vector, y_coords: Vector) -> Tuple[Matrix, Matrix]:
        """Generates 2D coordinate matrices ``(XX, YY)`` matching Cartesian ``(x, y)`` indexing.

        Args:
            x_coords: 1D horizontal coordinate :class:`Vector` of length ``W``.
            y_coords: 1D vertical coordinate :class:`Vector` of length ``H``.

        Returns:
            Tuple ``(XX, YY)`` where each matrix has shape ``(H, W)``,
            ``XX[r, c] = x_coords[c]`` and ``YY[r, c] = y_coords[r]``.

        Raises:
            TypeError: If ``x_coords`` or ``y_coords`` is not a :class:`Vector`.
        """
        if not isinstance(x_coords, Vector) or not isinstance(y_coords, Vector):
            raise TypeError("meshgrid requires Vector arguments for x_coords and y_coords.")
        x_list = x_coords.to_list()
        xx = cls([list(x_list) for _ in range(len(y_coords))])
        yy = cls([[y_val] * len(x_coords) for y_val in y_coords])
        return xx, yy

    @property
    def rows(self) -> int:
        """Returns number of matrix rows."""
        return self._rows

    @property
    def cols(self) -> int:
        """Returns number of matrix columns."""
        return self._cols

    @property
    def shape(self) -> Tuple[int, int]:
        """Returns ``(rows, cols)`` shape tuple."""
        return self._rows, self._cols

    def _validate_indices(self, row: int, col: int) -> None:
        """Validates integer type and matrix bounds for ``(row, col)``."""
        if isinstance(row, bool) or not isinstance(row, int) or isinstance(col, bool) or not isinstance(col, int):
            raise TypeError("Matrix indices must be integers.")
        if not (0 <= row < self._rows) or not (0 <= col < self._cols):
            raise IndexError(f"Index ({row}, {col}) out of bounds for Matrix shape {self.shape}.")

    def get(self, row: int, col: int) -> Scalar:
        """Returns element at ``(row, col)``."""
        self._validate_indices(row, col)
        return self._data[row][col]

    def set(self, row: int, col: int, value: ScalarInput) -> None:
        """Updates element at ``(row, col)`` with validated scalar."""
        self._validate_indices(row, col)
        self._data[row][col] = validate_scalar(value, "value")

    def row(self, index: int) -> Vector:
        """Returns row ``index`` as a :class:`Vector`."""
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("Row index must be an int.")
        if not (0 <= index < self._rows):
            raise IndexError(f"Row index {index} out of bounds for {self._rows} rows.")
        return Vector(self._data[index])

    def col(self, index: int) -> Vector:
        """Returns column ``index`` as a :class:`Vector`."""
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("Column index must be an int.")
        if not (0 <= index < self._cols):
            raise IndexError(f"Column index {index} out of bounds for {self._cols} cols.")
        return Vector([self._data[r][index] for r in range(self._rows)])

    def to_list(self) -> List[List[Scalar]]:
        """Returns a deep copy of the 2D element list."""
        return [list(r) for r in self._data]

    def to_real_list(self) -> List[List[float]]:
        """Returns a 2D list of Python floats, rejecting non-zero imaginary parts."""
        return [[_to_real(val, "to_real_list") for val in r] for r in self._data]

    def flatten(self) -> Vector:
        """Flattens the matrix in row-major order into a :class:`Vector`."""
        return Vector([val for r in self._data for val in r])

    def _check_same_shape(self, other: object, op_name: str) -> Matrix:
        """Validates that ``other`` is a Matrix of matching shape."""
        if not isinstance(other, Matrix):
            raise TypeError(f"{op_name} requires a Matrix, got {type(other).__name__}.")
        if self.shape != other.shape:
            raise ValueError(f"Matrix shape mismatch for {op_name}: {self.shape} vs {other.shape}.")
        return other

    def __add__(self, other: object) -> Matrix:
        """Adds two matrices of identical shape."""
        rhs = self._check_same_shape(other, "addition")
        return Matrix(
            [[a + b for a, b in zip(r1, r2)] for r1, r2 in zip(self._data, rhs._data)]
        )

    def __sub__(self, other: object) -> Matrix:
        """Subtracts two matrices of identical shape."""
        rhs = self._check_same_shape(other, "subtraction")
        return Matrix(
            [[a - b for a, b in zip(r1, r2)] for r1, r2 in zip(self._data, rhs._data)]
        )

    def __neg__(self) -> Matrix:
        """Returns the elementwise negated matrix ``-self``."""
        return Matrix([[-x for x in r] for r in self._data])

    def scale(self, scalar: ScalarInput) -> Matrix:
        """Multiplies every element by a real or Complex scalar."""
        s = validate_scalar(scalar, "scalar")
        return Matrix([[x * s for x in r] for r in self._data])

    def hadamard(self, other: Matrix) -> Matrix:
        """Computes elementwise Hadamard product of two identically shaped matrices."""
        rhs = self._check_same_shape(other, "hadamard product")
        return Matrix(
            [[a * b for a, b in zip(r1, r2)] for r1, r2 in zip(self._data, rhs._data)]
        )

    def matmul(self, other: Matrix) -> Matrix:
        """Computes standard matrix multiplication ``self @ other``.

        Raises:
            TypeError: If ``other`` is not a :class:`Matrix`.
            ValueError: If ``self.cols != other.rows``.
        """
        if not isinstance(other, Matrix):
            raise TypeError(f"matmul requires a Matrix, got {type(other).__name__}.")
        if self._cols != other._rows:
            raise ValueError(f"Incompatible shapes for matmul: {self.shape} and {other.shape}.")
        other_t = other.transpose()
        result: List[List[Scalar]] = []
        for row_a in self._data:
            res_row: List[Scalar] = []
            for col_b in other_t._data:
                acc: Scalar = 0.0
                for a, b in zip(row_a, col_b):
                    acc = acc + (a * b)
                res_row.append(acc)
            result.append(res_row)
        return Matrix(result)

    def transpose(self) -> Matrix:
        """Returns the transpose ``M^T``."""
        return Matrix([[self._data[r][c] for r in range(self._rows)] for c in range(self._cols)])

    def conjugate_transpose(self) -> Matrix:
        """Returns the Hermitian conjugate transpose ``M^H``."""
        def _conj(x: Scalar) -> Scalar:
            """Return complex conjugate of scalar ``x``."""
            return x.conjugate() if isinstance(x, Complex) else x

        return Matrix([[_conj(self._data[r][c]) for r in range(self._rows)] for c in range(self._cols)])

    def abs_squared(self) -> Matrix:
        """Returns a real Matrix where each entry is ``|M[r, c]|^2``."""
        return Matrix([[_abs_sq(x) for x in r] for r in self._data])

    def sum(self) -> Scalar:
        """Returns the sum of all matrix elements."""
        acc: Scalar = 0.0
        for row_vals in self._data:
            for val in row_vals:
                acc = acc + val
        return acc

    def min(self) -> float:
        """Returns the minimum value across all elements of a real Matrix."""
        real_rows = self.to_real_list()
        return min(min(r) for r in real_rows)

    def max(self) -> float:
        """Returns the maximum value across all elements of a real Matrix."""
        real_rows = self.to_real_list()
        return max(max(r) for r in real_rows)

    def normalized_peak(self) -> Matrix:
        """Normalizes a real non-negative matrix so its peak value equals 1.0."""
        real_rows = self.to_real_list()
        peak = max(max(r) for r in real_rows)
        if peak <= 0.0:
            return Matrix.zeros(self._rows, self._cols)
        return Matrix([[v / peak for v in r] for r in real_rows])

    def crop(self, row_start: int, row_end: int, col_start: int, col_end: int) -> Matrix:
        """Extracts submatrix ``M[row_start:row_end, col_start:col_end]``.

        Raises:
            TypeError: If any slice bound is not an int.
            ValueError: If slice bounds are out of range or produce an empty crop.
        """
        for name, v in [("row_start", row_start), ("row_end", row_end), ("col_start", col_start), ("col_end", col_end)]:
            if isinstance(v, bool) or not isinstance(v, int):
                raise TypeError(f"{name} must be an int.")
        if not (0 <= row_start < row_end <= self._rows) or not (0 <= col_start < col_end <= self._cols):
            raise ValueError(
                f"Invalid crop bounds ({row_start}:{row_end}, {col_start}:{col_end}) for shape {self.shape}."
            )
        return Matrix([self._data[r][col_start:col_end] for r in range(row_start, row_end)])

    def resample_bilinear(self, target_rows: int, target_cols: int) -> Matrix:
        """Resamples a real-valued matrix to ``(target_rows, target_cols)`` via bilinear interpolation.

        Args:
            target_rows: Desired output height (``> 0``).
            target_cols: Desired output width (``> 0``).

        Returns:
            Resampled real :class:`Matrix` of shape ``(target_rows, target_cols)``.
        """
        out_r = validate_positive_int(target_rows, "target_rows")
        out_c = validate_positive_int(target_cols, "target_cols")
        src = self.to_real_list()

        if out_r == self._rows and out_c == self._cols:
            return Matrix(src)

        result: List[List[float]] = []
        row_scale = (self._rows - 1) / float(out_r - 1) if out_r > 1 and self._rows > 1 else 0.0
        col_scale = (self._cols - 1) / float(out_c - 1) if out_c > 1 and self._cols > 1 else 0.0

        for r in range(out_r):
            sy = r * row_scale
            y0 = int(math.floor(sy))
            y1 = min(self._rows - 1, y0 + 1)
            wy = sy - y0
            row_y0 = src[y0]
            row_y1 = src[y1]
            out_row: List[float] = []
            for c in range(out_c):
                sx = c * col_scale
                x0 = int(math.floor(sx))
                x1 = min(self._cols - 1, x0 + 1)
                wx = sx - x0
                v00 = row_y0[x0]
                v01 = row_y0[x1]
                v10 = row_y1[x0]
                v11 = row_y1[x1]
                top = v00 * (1.0 - wx) + v01 * wx
                bot = v10 * (1.0 - wx) + v11 * wx
                out_row.append(top * (1.0 - wy) + bot * wy)
            result.append(out_row)

        return Matrix(result)

    def __eq__(self, other: object) -> bool:
        """Checks elementwise equality with another Matrix."""
        if not isinstance(other, Matrix):
            return False
        return self._data == other._data

    def __repr__(self) -> str:
        """Returns developer string representation."""
        return f"Matrix(shape={self.shape})"
