"""Monotonic /clock coordinator. Pure Python so the contract can be tested without ROS.

Startup: advance virtual clock on wall time to activate Nav2 lifecycle/timers.
Episode: anchor once to the current virtual time; advance ONLY with PyBullet sim time.
No backward clock jumps. While PyBullet computes, simulation time pauses for Nav2 too.
"""
from __future__ import annotations
import math


class SynchronizedClock:
    def __init__(self, initial=1.0):
        self.seconds=float(initial)
        self.wall_last=None
        self.episode_started=False
        self.anchor=None
        self.last_episode_t=None

    def heartbeat(self, wall_now):
        wall_now=float(wall_now)
        if self.wall_last is not None and not self.episode_started:
            delta=max(0.0,min(wall_now-self.wall_last,2.0))
            self.seconds+=delta
        self.wall_last=wall_now
        return self.seconds

    def episode_time(self, simulation_seconds):
        t=float(simulation_seconds)
        if not math.isfinite(t) or t < 0:
            raise ValueError('Invalid simulated time')
        if not self.episode_started:
            self.episode_started=True
            self.anchor=self.seconds-t
        if self.last_episode_t is not None and t+1e-8 < self.last_episode_t:
            raise RuntimeError('PyBullet time went backward')
        self.last_episode_t=t
        self.seconds=max(self.seconds,self.anchor+t)
        return self.seconds

    def stamp_parts(self):
        ns=int(round(self.seconds*1_000_000_000))
        return divmod(ns,1_000_000_000)
