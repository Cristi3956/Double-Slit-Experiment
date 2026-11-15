"""Custom complex number mathematics module built from scratch.

Provides a standalone, validated :class:`Complex` number implementation supporting
rectangular and polar representations, Euler's formula, complex exponentials,
powers, conjugates, and full arithmetic operators without relying on third-party
numerical libraries.
"""

from __future__ import annotations

import math
from typing import Tuple, Union

RealScalar = Union[int, float]


def validate_real_number(value: object, name: str = "value") -> float:
    """Validates that an input is a finite real scalar (not bool, NaN, or Inf).

    Args:
        value: Candidate scalar value to validate.
        name: Parameter name used in descriptive error messages.

    Returns:
        Validated finite floating-point number.

    Raises:
        TypeError: If ``value`` is a boolean or not an ``int``/``float``.
        ValueError: If ``value`` is NaN or infinite.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite real number (int or float), got {type(value).__name__}.")
    fval = float(value)
    if math.isnan(fval) or math.isinf(fval):
        raise ValueError(f"{name} must be finite (not NaN or Inf), got {value!r}.")
    return fval


class Complex:
    """Immutable complex number z = a + b*i implemented from scratch.

    Attributes:
        real: Real component ``a``.
        imag: Imaginary component ``b``.
    """

    __slots__ = ("_real", "_imag")

    def __init__(self, real: RealScalar = 0.0, imag: RealScalar = 0.0) -> None:
        """Initializes a complex number from real and imaginary components.

        Args:
            real: Real component (default ``0.0``).
            imag: Imaginary component (default ``0.0``).

        Raises:
            TypeError: If either component is not a real int/float.
            ValueError: If either component is NaN or infinite.
        """
        self._real: float = validate_real_number(real, "real")
        self._imag: float = validate_real_number(imag, "imag")

    @property
    def real(self) -> float:
        """Returns the real part of the complex number."""
        return self._real

    @property
    def imag(self) -> float:
        """Returns the imaginary part of the complex number."""
        return self._imag

    @classmethod
    def from_polar(cls, radius: RealScalar, angle_rad: RealScalar) -> Complex:
        """Constructs a complex number from polar coordinates (r, theta).

        Args:
            radius: Non-negative radial magnitude ``r``.
            angle_rad: Phase angle ``theta`` in radians.

        Returns:
            Corresponding :class:`Complex` number ``r * (cos(theta) + i*sin(theta))``.

        Raises:
            TypeError: If ``radius`` or ``angle_rad`` is not a real number.
            ValueError: If ``radius`` is negative or any argument is non-finite.
        """
        r = validate_real_number(radius, "radius")
        theta = validate_real_number(angle_rad, "angle_rad")
        if r < 0.0:
            raise ValueError(f"radius must be non-negative, got {r}.")
        return cls(r * math.cos(theta), r * math.sin(theta))

    @classmethod
    def exp_i(cls, angle_rad: RealScalar) -> Complex:
        """Computes the unit complex exponential exp(i * theta) via Euler's formula.

        Args:
            angle_rad: Phase angle ``theta`` in radians.

        Returns:
            Unit-modulus complex number ``cos(theta) + i*sin(theta)``.

        Raises:
            TypeError: If ``angle_rad`` is not a real number.
            ValueError: If ``angle_rad`` is NaN or infinite.
        """
        theta = validate_real_number(angle_rad, "angle_rad")
        return cls(math.cos(theta), math.sin(theta))

    def conjugate(self) -> Complex:
        """Returns the complex conjugate ``a - b*i``."""
        return Complex(self._real, -self._imag)

    def magnitude_squared(self) -> float:
        """Returns the squared modulus ``|z|^2 = a^2 + b^2``."""
        return self._real * self._real + self._imag * self._imag

    def magnitude(self) -> float:
        """Returns the Euclidean modulus ``|z| = sqrt(a^2 + b^2)``."""
        return math.hypot(self._real, self._imag)

    def phase(self) -> float:
        """Returns the principal argument ``atan2(b, a)`` in radians within ``[-pi, pi]``."""
        return math.atan2(self._imag, self._real)

    def to_polar(self) -> Tuple[float, float]:
        """Converts rectangular coordinates to polar form ``(magnitude, phase_rad)``.

        Returns:
            Tuple ``(r, theta)`` with ``r >= 0`` and ``theta`` in ``[-pi, pi]``.
        """
        return self.magnitude(), self.phase()

    def exp(self) -> Complex:
        """Computes the complex exponential ``exp(a + b*i) = exp(a) * (cos(b) + i*sin(b))``.

        Returns:
            Resulting :class:`Complex` value.

        Raises:
            OverflowError: If ``exp(real)`` overflows IEEE-754 float64 limits.
        """
        scale = math.exp(self._real)
        return Complex(scale * math.cos(self._imag), scale * math.sin(self._imag))

    def is_close(self, other: object, tol: float = 1e-9) -> bool:
        """Checks whether this complex number equals another within tolerance.

        Args:
            other: Another :class:`Complex` or real scalar.
            tol: Non-negative maximum componentwise/Euclidean tolerance.

        Returns:
            ``True`` if ``|self - other| <= tol``, otherwise ``False``.

        Raises:
            ValueError: If ``tol`` is negative or non-finite.
        """
        t = validate_real_number(tol, "tol")
        if t < 0.0:
            raise ValueError(f"tol must be non-negative, got {t}.")
        if isinstance(other, Complex):
            return math.hypot(self._real - other._real, self._imag - other._imag) <= t
        if not isinstance(other, bool) and isinstance(other, (int, float)):
            r = validate_real_number(other, "other")
            return math.hypot(self._real - r, self._imag) <= t
        return False

    def _coerce(self, other: object) -> Complex:
        """Coerces a real scalar or Complex operand into a validated Complex instance."""
        if isinstance(other, Complex):
            return other
        if not isinstance(other, bool) and isinstance(other, (int, float)):
            return Complex(other, 0.0)
        raise TypeError(f"Unsupported operand type for Complex arithmetic: {type(other).__name__}.")

    def __add__(self, other: object) -> Complex:
        """Adds a Complex or real scalar to this Complex number."""
        rhs = self._coerce(other)
        return Complex(self._real + rhs._real, self._imag + rhs._imag)

    def __radd__(self, other: object) -> Complex:
        """Supports ``real + Complex``."""
        return self.__add__(other)

    def __sub__(self, other: object) -> Complex:
        """Subtracts a Complex or real scalar from this Complex number."""
        rhs = self._coerce(other)
        return Complex(self._real - rhs._real, self._imag - rhs._imag)

    def __rsub__(self, other: object) -> Complex:
        """Supports ``real - Complex``."""
        lhs = self._coerce(other)
        return Complex(lhs._real - self._real, lhs._imag - self._imag)

    def __mul__(self, other: object) -> Complex:
        """Multiplies this Complex number by another Complex or real scalar."""
        rhs = self._coerce(other)
        return Complex(
            self._real * rhs._real - self._imag * rhs._imag,
            self._real * rhs._imag + self._imag * rhs._real,
        )

    def __rmul__(self, other: object) -> Complex:
        """Supports ``real * Complex``."""
        return self.__mul__(other)

    def __truediv__(self, other: object) -> Complex:
        """Divides this Complex number by a non-zero Complex or real scalar.

        Raises:
            ZeroDivisionError: If the divisor has zero magnitude.
        """
        rhs = self._coerce(other)
        denom = rhs._real * rhs._real + rhs._imag * rhs._imag
        if denom == 0.0:
            raise ZeroDivisionError("Cannot divide Complex number by zero.")
        return Complex(
            (self._real * rhs._real + self._imag * rhs._imag) / denom,
            (self._imag * rhs._real - self._real * rhs._imag) / denom,
        )

    def __rtruediv__(self, other: object) -> Complex:
        """Supports ``real / Complex``.

        Raises:
            ZeroDivisionError: If this Complex number is zero.
        """
        lhs = self._coerce(other)
        return lhs.__truediv__(self)

    def __pow__(self, exponent: object) -> Complex:
        """Raises this Complex number to an integer power via binary exponentiation.

        Args:
            exponent: Integer exponent (positive, zero, or negative).

        Returns:
            ``self ** exponent``.

        Raises:
            TypeError: If ``exponent`` is not an integer (or is a bool).
            ZeroDivisionError: If ``self == 0`` and ``exponent < 0``.
        """
        if isinstance(exponent, bool) or not isinstance(exponent, int):
            raise TypeError(f"Complex power exponent must be an int, got {type(exponent).__name__}.")
        if exponent == 0:
            return Complex(1.0, 0.0)
        if exponent < 0:
            if self._real == 0.0 and self._imag == 0.0:
                raise ZeroDivisionError("Cannot raise zero Complex number to a negative power.")
            return Complex(1.0, 0.0) / (self ** (-exponent))

        result = Complex(1.0, 0.0)
        base = self
        n = exponent
        while n > 0:
            if n & 1:
                result = result * base
            base = base * base
            n >>= 1
        return result

    def __neg__(self) -> Complex:
        """Returns the additive inverse ``-a - b*i``."""
        return Complex(-self._real, -self._imag)

    def __pos__(self) -> Complex:
        """Returns a copy ``+self``."""
        return Complex(self._real, self._imag)

    def __abs__(self) -> float:
        """Returns ``|self|``."""
        return self.magnitude()

    def __eq__(self, other: object) -> bool:
        """Checks exact equality against another Complex or real scalar."""
        if isinstance(other, Complex):
            return self._real == other._real and self._imag == other._imag
        if not isinstance(other, bool) and isinstance(other, (int, float)):
            return self._real == float(other) and self._imag == 0.0
        return False

    def __repr__(self) -> str:
        """Returns an unambiguous developer string representation."""
        return f"Complex({self._real!r}, {self._imag!r})"

    def __str__(self) -> str:
        """Returns a human-readable ``a + bi`` or ``a - bi`` formatted string."""
        sign = "+" if self._imag >= 0.0 else "-"
        return f"({self._real:.6g} {sign} {abs(self._imag):.6g}i)"
