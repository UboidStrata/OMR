"""Solver-step shaft work and optional identified electrical losses.

The default preserves the repaired engine's per-wheel accumulation order.
Electrical estimates are passive and require an explicit parameter source.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
import math

ENERGY_MODEL = "wheel_shaft_work_v2"
KNOWN_WORK_MODELS = frozenset((ENERGY_MODEL, "joint_mechanical_work_v1", "joint_mechanical_work_v2"))

@dataclass(frozen=True)
class ElectricalModel:
    """Wheel-equivalent DC motor losses, plus a shared auxiliary load.

    torque_loss_w_per_nm2 is an identified wheel-equivalent R / Kt**2
    coefficient, including the gear ratio. speed_loss_w_per_rad_s2 captures
    identified speed-dependent losses. Neither coefficient is a Husky default.
    Efficiencies describe bus conversion, avoiding a second motor-loss factor.
    """
    torque_loss_w_per_nm2: float
    speed_loss_w_per_rad_s2: float
    auxiliary_power_w: float
    motoring_efficiency: float
    regen_efficiency: float
    max_regen_power_w: float
    source: str
    calibration_id: str | None = None

    def __post_init__(self):
        for name in ("torque_loss_w_per_nm2", "speed_loss_w_per_rad_s2",
                     "auxiliary_power_w", "max_regen_power_w"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("motoring_efficiency", "regen_efficiency"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.motoring_efficiency == 0:
            raise ValueError("motoring_efficiency must be positive")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("Electrical model requires a parameter source")
        if self.calibration_id is not None and (not isinstance(self.calibration_id, str) or not self.calibration_id.strip()):
            raise ValueError("calibration_id must name the external calibration, or be null")

    @classmethod
    def from_config(cls, cfg):
        if cfg is None or isinstance(cfg, cls):
            return cfg
        if not isinstance(cfg, dict):
            raise ValueError("energy_model must be an electrical-model object or null")
        try:
            return cls(**cfg)
        except TypeError as error:
            raise ValueError(f"Invalid electrical model fields: {error}") from error


def signed_linear_integral(start, end, dt):
    """Positive/negative area of linearly varying signed power, including a zero crossing."""
    if start >= 0 and end >= 0:
        return .5 * (start + end) * dt, 0.
    if start <= 0 and end <= 0:
        return 0., -.5 * (start + end) * dt
    fraction = abs(start) / (abs(start) + abs(end))
    before = .5 * abs(start) * fraction * dt
    after = .5 * abs(end) * (1 - fraction) * dt
    return (before, after) if start > 0 else (after, before)


def _roots(a, b, c):
    if a == 0:
        return [] if b == 0 else [-c/b]
    discriminant = b*b - 4*a*c
    if discriminant < 0:
        return []
    q = -.5 * (b + math.copysign(math.sqrt(discriminant), b))
    return [-b/(2*a)] if q == 0 else [q/a, c/q]


def _area(polynomial, left, right):
    a, b, c = polynomial
    return a*(right**3-left**3)/3 + b*(right**2-left**2)/2 + c*(right-left)


def _value(polynomial, point):
    a, b, c = polynomial
    return (a*point+b)*point+c


def _electrical_step(polynomials, model, dt):
    """Exact sign/cap integration for constant torque and linear wheel velocity."""
    cuts = sorted({0., 1.} | {x for poly in polynomials for x in _roots(*poly) if 0 < x < 1})
    draw = recovered = 0.
    for left, right in zip(cuts[:-1], cuts[1:]):
        midpoint = .5*(left+right)
        generating = [0., 0., 0.]
        for poly in polynomials:
            if _value(poly, midpoint) >= 0:
                draw += max(0., _area(poly, left, right)) / model.motoring_efficiency
            else:
                for i, coefficient in enumerate(poly):
                    generating[i] -= model.regen_efficiency * coefficient
        # Sum wheel generation before applying the shared pack/controller cap.
        if model.regen_efficiency and model.max_regen_power_w:
            a, b, c = generating
            subcuts = sorted({left, right} | {x for x in _roots(a,b,c-model.max_regen_power_w) if left < x < right})
            for lo, hi in zip(subcuts[:-1], subcuts[1:]):
                if _value(generating, .5*(lo+hi)) >= model.max_regen_power_w:
                    recovered += model.max_regen_power_w*(hi-lo)
                else:
                    recovered += max(0., _area(generating, lo, hi))
    return draw*dt, recovered*dt


@dataclass
class MechanicalWork:
    positive_j: float = 0.0
    negative_j: float = 0.0
    elapsed_s: float = 0.0
    electrical_model: ElectricalModel | dict | None = None
    samples: int = 0
    electrical_draw_j: float = 0.0
    recovered_j: float = 0.0
    auxiliary_j: float = 0.0
    motor_loss_j: float = 0.0

    def __post_init__(self):
        self.electrical_model = ElectricalModel.from_config(self.electrical_model)

    def add(self, torque, velocity_before, velocity_after, dt):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Work integration requires positive finite dt")
        if not (len(torque) == len(velocity_before) == len(velocity_after)) or not len(torque):
            raise ValueError("Wheel torque and velocity vectors must match")
        if not all(math.isfinite(x) for vector in (torque, velocity_before, velocity_after) for x in vector):
            raise ValueError("Nonfinite wheel-work sample")
        model = self.electrical_model
        powers = []
        for tau, w0, w1 in zip(torque, velocity_before, velocity_after):
            # Preserve the default's arithmetic, including per-wheel addition.
            pos, neg = signed_linear_integral(tau*w0, tau*w1, dt)
            self.positive_j += pos
            self.negative_j += neg
            if model is not None:
                c_tau = model.torque_loss_w_per_nm2
                c_speed = model.speed_loss_w_per_rad_s2
                self.motor_loss_j += c_tau*tau*tau*dt + c_speed*(w0*w0+w0*w1+w1*w1)*dt/3
                delta = w1-w0
                powers.append((c_speed*delta*delta, tau*delta+2*c_speed*w0*delta,
                               tau*w0+c_tau*tau*tau+c_speed*w0*w0))
        if model is not None:
            draw, recovered = _electrical_step(powers, model, dt)
            self.electrical_draw_j += draw
            self.recovered_j += recovered
            self.auxiliary_j += model.auxiliary_power_w*dt
        self.elapsed_s += dt
        self.samples += 1

    def summary(self, distance_m, mass_kg, sample_hz=120):
        if not math.isfinite(distance_m) or distance_m < 0 or not math.isfinite(mass_kg) or mass_kg <= 0:
            raise ValueError("Invalid work normalization")
        per_m = self.positive_j/distance_m if distance_m > 0 else None
        report = dict(model=ENERGY_MODEL, unit="J", sample_hz=sample_hz,
                      positive_work_j=self.positive_j, negative_work_j=self.negative_j,
                      net_work_j=self.positive_j-self.negative_j,
                      positive_work_per_m=per_m, work_per_m_j=per_m,
                      specific_work_j_per_kg_m=None if per_m is None else per_m/mass_kg,
                      mechanical_cost_of_transport=None if per_m is None else per_m/(mass_kg*9.81),
                      elapsed_s=self.elapsed_s, samples=self.samples, battery_energy_j=None,
                      estimated_battery_energy_j=None,
                      note="Simulated wheel shaft work; electrical loss estimates are separate.")
        model = self.electrical_model
        if model is not None:
            net = self.electrical_draw_j+self.auxiliary_j-self.recovered_j
            report.update(estimated_battery_energy_j=net,
                          estimated_battery_energy_per_m_j=net/distance_m if distance_m else None,
                          electrical=dict(model="wheel_equivalent_dc_losses_v1", parameters=asdict(model),
                              parameterized_motor_loss_j=self.motor_loss_j, bus_motor_draw_j=self.electrical_draw_j,
                              auxiliary_draw_j=self.auxiliary_j, recovered_j=self.recovered_j, measured=False,
                              qualification="Parameterized estimate; validate against held-out electrical measurements."))
        return report
