#!/usr/bin/env python3
r"""
    python train/train_rl.py --minutes 120 --workers 8 --out runs/a

WHAT THE REPO DOES (read from rescue_run/ before writing this)
  Observation (112 floats, encode_training_v2_observation):
    [0:32]    LiDAR / 30 m, ray 0 = heading, counter-clockwise
    [32:42]   forward vel, lateral vel, climb vel, (z-5)/5, battery, health, damage front/side/rear/body
    [42]      time left / 120 s
    [43:109]  6 task blocks x 11: cos, sin of body-frame bearing, dist/250, dist/30, priority/5, mandatory,
              pending, selected, tension, time-to-escalation/120, escalation rate
    [109:112] previous [speed, turn, climb]
  Action (10, in [-1, 1]): 6 task preferences, HOLD preference (argmax over pending tasks + HOLD),
    then speed (-1 stop .. +1 = 12 m/s), turn (+1 = left 90 deg/s), climb (+1 = up 3 m/s, ceiling 25 m).
  Step rate: one decision every 0.1 s (2 physics substeps of 0.05 s); episode = 120 s = up to 1200 steps,
    ending early on: all 6 tasks served, drone destroyed, leaving the map, battery empty.
    Collisions are NOT terminal (they damage the drone) unless damage becomes critical.
  J (rescue_run/eval/scoring.py, lower is better), per episode:
    feasible (both mandatory served, no hard failure):
        J = .40(1-coverage) + .25 T/120 + .15 battery_used + .10 dist3d/1440 + .10 urgency/72000
    infeasible: J = 1.25 + .75 (1 - priority-weighted mandatory progress)
  Splits: train = 75 maps (25 per difficulty), val = 30 maps (10 per difficulty), sample = 25.

HOW THIS TRAINS FAST
  * A C port of the simulator (compiled with gcc at start) runs hundreds of thousands of steps/s per core.
    It is compared step by step with the official Python env at every start and training refuses to run
    if they differ.
  * Val selection: every --eval-every updates the deterministic policy flies all 30 val maps in the C
    simulator (about a second) and is scored with the repo's own scoring.score. Each new best is then
    re-checked in a low-priority background process with the official env, the official evaluator and the
    real submission/agent.py (minutes, because that env is slow); one final check runs at the end.
  * The network decides every --repeat (3) simulator steps = 0.3 s; agent.py does exactly the same.
  * The controller head is conditioned on the task the selector chose. Progress-toward-that-task shaping
    enters ONLY the controller's advantage; the selector is trained on the unshaped mission reward, so
    the shaping cannot bias which task gets chosen.
  * --workers = CPU threads for the learner and simulator, and processes for evaluation.

Only the public train maps are used (with --augment 1, also mirrored copies, random initial heading and
re-drawn priorities/mandatory flags on those same maps). Val maps are used only to pick the checkpoint.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import argparse
import ctypes
import importlib.util
import json
import math
import multiprocessing as mp
import shutil
import signal
import statistics
import subprocess
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import evaluate_local  # noqa: E402  (official evaluation loop and configs)
from rescue_run.bench.splits import load_split  # noqa: E402
from rescue_run.env.environment import Environment  # noqa: E402
from rescue_run.env.gym_training_v2 import DroneRescueTrainingV2Env  # noqa: E402
from rescue_run.eval import scoring  # noqa: E402

AGENT_FILE = ROOT / "submission" / "agent.py"
_spec = importlib.util.spec_from_file_location("rr_submission_agent", AGENT_FILE)
agent_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(agent_mod)  # type: ignore[union-attr]
Net, OFFSETS, FEAT_DIM, OBS_DIM = agent_mod.Net, agent_mod.OFFSETS, agent_mod.FEAT_DIM, agent_mod.OBS_DIM

DIFFS = ("easy", "medium", "hard")
STAGE_DIFFS = (("easy",), ("easy", "medium"), DIFFS)
STAGE_CAP = (60.0, 90.0, 120.0)  # episode cap in seconds per curriculum stage
NOUT = 18
STATUS = {1: "SUCCESS", 2: "DRONE_DESTROYED", 3: "OUT_OF_BOUNDS", 4: "BATTERY_DEPLETED", 5: "TIME_LIMIT", 6: "CAP"}

# --------------------------------------------------------------------------------------------- C simulator
C_SOURCE = r"""
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define NT 6
#define NR 32
#define NH 5
#define HIST 14
#define OBS 112
#define FEAT (OBS + NH*NR)
#define NOUT 18
static const int OFFS[NH] = {1,2,4,8,14};
static const double PI = 3.14159265358979323846;
static const double MAXV = 12.0, MAXA = 4.0, MAXTURN = 1.5707963267948966, MAXVZ = 3.0, ZMAX = 25.0, RAD = 0.5;
static const double DT = 0.05, TMAX = 120.0, SIZEX = 240.0, SIZEY = 180.0, LMAX = 30.0;

typedef struct { double x0,y0,x1,y1,top; } Box;
typedef struct { int first, n; double px[NT], py[NT], pr[NT], sx, sy; } Map;
typedef struct {
  int map, status, contact, target;
  double x,y,z,hd,spd,vz,tr,bat,df,ds,dr,db,sign,lfac,t,cap,dist3d,lx,ly,lz;
  int mand[NT], st[NT];
  double prio[NT], tau0[NT], rate[NT], act[NT], stime[NT], wait[NT];
  float prev[3], cur[NR], hist[HIST][NR];
  int hpos;
} Env;

static Box *B; static Map *M; static Env *E; static int NE;

void sim_init(int n_envs, int n_maps, const int *counts, const double *boxes, const double *pts, const double *starts) {
  int total = 0; for (int m=0;m<n_maps;m++) total += counts[m];
  free(B); free(M); free(E);
  B = (Box*)malloc(sizeof(Box)*total); M = (Map*)calloc(n_maps, sizeof(Map)); E = (Env*)calloc(n_envs, sizeof(Env));
  NE = n_envs;
  memcpy(B, boxes, sizeof(Box)*total);
  int first = 0;
  for (int m=0;m<n_maps;m++) {
    M[m].first = first; M[m].n = counts[m]; first += counts[m];
    for (int i=0;i<NT;i++) { M[m].px[i]=pts[(m*NT+i)*3]; M[m].py[i]=pts[(m*NT+i)*3+1]; M[m].pr[i]=pts[(m*NT+i)*3+2]; }
    M[m].sx = starts[2*m]; M[m].sy = starts[2*m+1];
  }
}

void sim_reset(int i, int map, const double *tasks, double heading, double cap) {
  Env *e = &E[i]; memset(e, 0, sizeof(Env));
  e->map = map; e->contact = -1; e->target = -1; e->x = M[map].sx; e->y = M[map].sy; e->z = 5.0;
  e->hd = heading; e->bat = 1.0; e->lfac = 1.0; e->cap = cap; e->lx = e->x; e->ly = e->y; e->lz = e->z;
  for (int k=0;k<NT;k++) {
    e->mand[k] = tasks[k*5] > 0.5; e->prio[k] = tasks[k*5+1]; e->tau0[k] = tasks[k*5+2];
    e->rate[k] = tasks[k*5+3]; e->act[k] = tasks[k*5+4];
  }
  for (int h=0;h<HIST;h++) for (int r=0;r<NR;r++) e->hist[h][r] = 1.0f;
}

static double wrap(double a) { double m = fmod(a + PI, 2.0*PI); if (m < 0) m += 2.0*PI; return m - PI; }
static double clampd(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }

static int circle_box(double cx, double cy, const Box *o, double *pen, double *nx, double *ny) {
  double qx = clampd(cx, o->x0, o->x1), qy = clampd(cy, o->y0, o->y1);
  double dx = cx-qx, dy = cy-qy, d2 = dx*dx+dy*dy;
  if (d2 < 1e-12) {
    double dl = cx-o->x0, dr = o->x1-cx, db = cy-o->y0, dt = o->y1-cy;
    double md = fmin(fmin(dl,dr), fmin(db,dt));
    *pen = RAD + md;
    if (md == dl) { *nx=-1; *ny=0; } else if (md == dr) { *nx=1; *ny=0; }
    else if (md == db) { *nx=0; *ny=-1; } else { *nx=0; *ny=1; }
    return 1;
  }
  if (d2 < RAD*RAD) { double d = sqrt(d2); *pen = RAD-d; *nx = dx/d; *ny = dy/d; return 1; }
  *pen = 0; *nx = 0; *ny = 0; return 0;
}

/* deepest static overlap: returns box index or -1 */
static int static_collision(const Map *m, double x, double y, double z, double *pen, double *nx, double *ny) {
  int best = -1; *pen = 0;
  for (int k=0;k<m->n;k++) {
    const Box *o = &B[m->first+k];
    if (z >= o->top || z < 0.0) continue;
    double p, ax, ay;
    if (circle_box(x, y, o, &p, &ax, &ay) && (best < 0 || p > *pen)) { best = k; *pen = p; *nx = ax; *ny = ay; }
  }
  return best;
}

/* side of impact: 0 front, 1 left, 2 rear, 3 right */
static int side_of(double nx, double ny, double yaw) {
  double vx = -nx, vy = -ny, c = cos(yaw), s = sin(yaw);
  double a = atan2(-vx*s + vy*c, vx*c + vy*s);
  if (-PI/4.0 <= a && a <= PI/4.0) return 0;
  if (PI/4.0 < a && a <= 3.0*PI/4.0) return 1;
  if (-3.0*PI/4.0 <= a && a < -PI/4.0) return 3;
  return 2;
}

/* swept circle against one box: first contact fraction, or -1 */
static double swept_box(const Box *o, double x0, double y0, double z0, double x1, double y1, double z1) {
  double dx = x1-x0, dy = y1-y0;
  double bp[6]; int nb = 2; bp[0]=0.0; bp[1]=1.0;
  double bnd[4] = {o->x0, o->x1, o->y0, o->y1};
  for (int k=0;k<4;k++) {
    double org = k<2 ? x0 : y0, del = k<2 ? dx : dy;
    if (fabs(del) > 1e-15) { double f = (bnd[k]-org)/del; if (f > 0.0 && f < 1.0) bp[nb++] = f; }
  }
  for (int i=1;i<nb;i++) { double v = bp[i]; int j = i-1; while (j>=0 && bp[j]>v) { bp[j+1]=bp[j]; j--; } bp[j+1]=v; }
  int nu = 1; for (int i=1;i<nb;i++) if (bp[i] != bp[nu-1]) bp[nu++] = bp[i];
  double il[8], ih[8]; int ni = 0; const double eps = 1e-12;
  for (int s=0;s+1<nu;s++) {
    double lo = bp[s], hi = bp[s+1];
    if (hi-lo <= eps) continue;
    double mid = 0.5*(lo+hi), xm = x0+dx*mid, ym = y0+dy*mid, ax, bx, ay, by;
    if (xm < o->x0) { ax=dx; bx=x0-o->x0; } else if (xm > o->x1) { ax=dx; bx=x0-o->x1; } else { ax=0; bx=0; }
    if (ym < o->y0) { ay=dy; by=y0-o->y0; } else if (ym > o->y1) { ay=dy; by=y0-o->y1; } else { ay=0; by=0; }
    double qa = ax*ax+ay*ay, qb = 2.0*(ax*bx+ay*by), qc = bx*bx+by*by-RAD*RAD;
    if (qa <= eps) { if (qc <= eps) { il[ni]=lo; ih[ni]=hi; ni++; } continue; }
    double disc = qb*qb-4.0*qa*qc;
    if (disc < -eps) continue;
    double rd = sqrt(fmax(0.0, disc)), r1 = (-qb-rd)/(2.0*qa), r2 = (-qb+rd)/(2.0*qa);
    double en = fmax(lo, r1), ex = fmin(hi, r2);
    if (en <= ex+eps) { il[ni]=fmax(lo,en); ih[ni]=fmin(hi,ex); ni++; }
  }
  if (!ni) return -1.0;
  int nm = 1;
  for (int i=1;i<ni;i++) { if (il[i] <= ih[nm-1]+1e-10) ih[nm-1] = fmax(ih[nm-1], ih[i]); else { il[nm]=il[i]; ih[nm]=ih[i]; nm++; } }
  double dz = z1-z0, vlo, vhi;
  if (fabs(dz) <= 1e-15) { if (!(0.0 <= z0 && z0 < o->top)) return -1.0; vlo=0; vhi=1; }
  else {
    double lo, hi;
    if (dz > 0) { lo = fmax(0.0, (0.0-z0)/dz); hi = fmin(1.0, (o->top-z0)/dz); }
    else { lo = fmax(0.0, (o->top-z0)/dz); hi = fmin(1.0, (0.0-z0)/dz); }
    if (hi < lo-1e-12) return -1.0;
    if (hi-lo <= 1e-12) { double z = z0+dz*lo; if (!(0.0 <= z && z < o->top)) return -1.0; }
    vlo = fmax(0.0, lo); vhi = fmin(1.0, hi);
  }
  for (int i=0;i<nm;i++) {
    double lo = fmax(il[i], vlo), hi = fmin(ih[i], vhi);
    if (lo > hi+1e-10) continue;
    if (hi-lo <= 1e-12) { double z = z0+(z1-z0)*lo; if (!(0.0 <= z && z < o->top)) continue; }
    return fmin(1.0, fmax(0.0, lo));
  }
  return -1.0;
}

typedef struct { int obst, side; double frac, pen; } Hit;

static Hit swept_collision(const Map *m, double x0, double y0, double z0, double x1, double y1, double z1,
                           double yaw0, double yaw1) {
  Hit best = {-1, 0, 2.0, 0.0};
  double hdelta = wrap(yaw1-yaw0);
  double lox = fmin(x0,x1)-RAD-1e-6, hix = fmax(x0,x1)+RAD+1e-6, loy = fmin(y0,y1)-RAD-1e-6, hiy = fmax(y0,y1)+RAD+1e-6;
  for (int k=0;k<m->n;k++) {
    const Box *o = &B[m->first+k];
    if (o->x1 < lox || o->x0 > hix || o->y1 < loy || o->y0 > hiy) continue;
    if (fmin(z0,z1) >= o->top) continue;
    double t = swept_box(o, x0,y0,z0, x1,y1,z1);
    if (t < 0) continue;
    if (best.obst >= 0 && !(t < best.frac-1e-10)) continue;
    double x = x0+(x1-x0)*t, y = y0+(y1-y0)*t, z = z0+(z1-z0)*t, yaw = yaw0+hdelta*t;
    double nx = x - clampd(x, o->x0, o->x1), ny = y - clampd(y, o->y0, o->y1), len = hypot(nx, ny);
    if (len > 1e-12) { nx/=len; ny/=len; }
    else {
      double a = x-o->x0, b = o->x1-x, c = y-o->y0, d = o->y1-y, mn = a; nx=-1; ny=0;
      if (b < mn) { mn=b; nx=1; ny=0; } if (c < mn) { mn=c; nx=0; ny=-1; } if (d < mn) { mn=d; nx=0; ny=1; }
    }
    double pen = 0.0;
    if (t <= 1e-10) {
      double p, sx, sy; int s = static_collision(m, x, y, z, &p, &sx, &sy);
      if (s == k) { pen = p; nx = sx; ny = sy; }
    }
    if (t <= 1e-10 && pen <= 1e-10) {
      double motion = nx*(x1-x0) + ny*(y1-y0);
      int ventry = (z0 >= o->top-1e-10 && z1 < z0-1e-10) || (z0 <= 1e-10 && z1 > z0+1e-10);
      if (motion >= -1e-10 && !ventry) continue;
    }
    best.obst = k; best.frac = t; best.pen = pen; best.side = side_of(nx, ny, yaw);
  }
  return best;
}

static double integrated_tension(const Env *e, int k, double start, double end) {
  if (end <= start) return 0.0;
  double cap = 100.0, init = fmin(e->tau0[k], cap), rate = e->rate[k], act = e->act[k];
  double integral = init * fmax(0.0, fmin(end, act) - start);
  double rs = fmax(start, act), dur = fmax(0.0, end - rs);
  if (dur <= 0.0) return integral;
  if (rate <= 0.0 || init >= cap) return integral + init*dur;
  double es = fmax(0.0, rs-act), ee = fmax(0.0, end-act), ttc = (cap-init)/rate;
  double ls = fmin(es, ttc), le = fmin(ee, ttc);
  if (le > ls) integral += init*(le-ls) + 0.5*rate*(le*le - ls*ls);
  integral += cap * fmax(0.0, ee - fmax(es, ttc));
  return integral;
}

static void task_clock(Env *e, double a, double b) {
  for (int k=0;k<NT;k++) if (e->st[k]==0) e->wait[k] += integrated_tension(e, k, a, b);
}

static double drain_rate(const Env *e) {
  double r = e->spd / MAXV;
  return (0.0031 + 0.008*r*r + 0.01*fmax(0.0, e->vz)) * (1.0 + e->db*1.5);
}

static void finish(Env *e, int status) {
  if (e->status) return;
  e->status = status; e->target = -1;
  if (status != 1) for (int k=0;k<NT;k++) if (e->st[k]==0) e->st[k]=2;
}

static double circle_entry(double x0, double y0, double x1, double y1, double cx, double cy, double rad) {
  double dx = x1-x0, dy = y1-y0, ox = x0-cx, oy = y0-cy, r2 = rad*rad;
  if (ox*ox+oy*oy <= r2+1e-12) { double ex = x1-cx, ey = y1-cy; return (ex*ex+ey*ey <= r2+1e-12) ? 1.0 : 0.0; }
  double qa = dx*dx+dy*dy;
  if (qa <= 1e-15) return -1.0;
  double qb = 2.0*(ox*dx+oy*dy), qc = ox*ox+oy*oy-r2, disc = qb*qb-4.0*qa*qc;
  if (disc < -1e-12) return -1.0;
  double rd = sqrt(fmax(0.0, disc)), en = (-qb-rd)/(2.0*qa), ex = (-qb+rd)/(2.0*qa);
  if (ex < -1e-12 || en > 1.0+1e-12) return -1.0;
  if (fmax(0.0, en) > fmin(1.0, ex)+1e-12) return -1.0;
  return fmin(1.0, fmax(0.0, en));
}

static double bounds_exit(double x0, double y0, double x1, double y1) {
  double lo = RAD, ux = SIZEX-RAD, uy = SIZEY-RAD;
  if (!(lo <= x0 && x0 <= ux && lo <= y0 && y0 <= uy)) return 0.0;
  if (lo <= x1 && x1 <= ux && lo <= y1 && y1 <= uy) return -1.0;
  double dx = x1-x0, dy = y1-y0, best = 2.0, v;
  if (x1 < lo && dx < 0) { v=(lo-x0)/dx; if (v>=-1e-12 && v<=1+1e-12 && v<best) best=v; }
  else if (x1 > ux && dx > 0) { v=(ux-x0)/dx; if (v>=-1e-12 && v<=1+1e-12 && v<best) best=v; }
  if (y1 < lo && dy < 0) { v=(lo-y0)/dy; if (v>=-1e-12 && v<=1+1e-12 && v<best) best=v; }
  else if (y1 > uy && dy > 0) { v=(uy-y0)/dy; if (v>=-1e-12 && v<=1+1e-12 && v<best) best=v; }
  return best > 1.5 ? -1.0 : fmin(1.0, fmax(0.0, best));
}

static double pending_mand_share(const Env *e) {
  double tot = 0, pend = 0;
  for (int k=0;k<NT;k++) if (e->mand[k]) { tot += e->prio[k]; if (e->st[k]!=1) pend += e->prio[k]; }
  return tot > 0 ? pend/tot : 0.0;
}

static void serve(Env *e, int k, double when) {
  e->st[k] = 1; e->stime[k] = when; if (e->target == k) e->target = -1;
}

static int all_served(const Env *e) { for (int k=0;k<NT;k++) if (e->st[k]!=1) return 0; return 1; }

/* one environment step (0.1 s), mirrors Environment.step under direct control */
static void tick(Env *e, int choice, const double *cmd, double *coll) {
  const Map *m = &M[e->map];
  e->target = (choice >= 0 && choice < NT && e->st[choice]==0) ? choice : -1;
  for (int sub=0; sub<2; sub++) {
    if (e->status) break;
    double remaining = TMAX - e->t;
    if (remaining <= 1e-12) { finish(e, 5); break; }
    double dt = fmin(DT, remaining), old_t = e->t;
    double sx=e->x, sy=e->y, sz=e->z, sh=e->hd, sv=e->spd, svz=e->vz, str_=e->tr, sbat=e->bat;
    double scale = (MAXA * fmax(0.1, 1.0 - 0.6*e->dr)) / MAXA;
    double drift = e->ds * 2.0 * e->sign;
    double target_speed = (cmd[0]+1.0)/2.0*MAXV, target_turn = cmd[1]*MAXTURN, target_vz = cmd[2]*MAXVZ;
    double mc = MAXA*scale*dt;
    e->spd += clampd(target_speed - e->spd, -mc, mc);
    double alpha = fmin(1.0, dt/0.3);
    e->tr += (target_turn - e->tr)*alpha; e->vz += (target_vz - e->vz)*alpha;
    e->hd = wrap(e->hd + e->tr*dt);
    double c = cos(e->hd), sn = sin(e->hd);
    e->x += (e->spd*c - drift*sn)*dt; e->y += (e->spd*sn + drift*c)*dt; e->z += e->vz*dt;
    if (e->z <= 0.0 || e->z >= ZMAX) { e->z = clampd(e->z, 0.0, ZMAX); e->vz = 0.0; }
    double ex=e->x, ey=e->y, ez=e->z, eh=e->hd, ev=e->spd, evz=e->vz, etr=e->tr;

    Hit hit = swept_collision(m, sx,sy,sz, ex,ey,ez, sh, eh);
    double cfrac = hit.obst >= 0 ? hit.frac : -1.0;
    double rate = drain_rate(e), bfrac = -1.0;
    if (sbat <= 1e-12) bfrac = 0.0;
    else if (rate > 0 && sbat <= rate*dt + 1e-12) bfrac = fmin(1.0, fmax(0.0, sbat/(rate*dt)));
    double ofrac = bounds_exit(sx,sy,ex,ey);
    double hf = -1.0; int htype = 0; /* 1 collision, 2 boundary, 3 battery */
    { double f[3] = {cfrac, ofrac, bfrac}; double mn = 2.0;
      for (int k=0;k<3;k++) if (f[k] >= 0 && f[k] < mn) mn = f[k];
      if (mn < 1.5) for (int k=0;k<3;k++) if (f[k] >= 0 && fabs(f[k]-mn) <= 1e-10) { hf = f[k]; htype = k+1; break; } }

    double fr[NT]; int id[NT], nd = 0;
    for (int k=0;k<NT;k++) if (e->st[k]==0) {
      double f = circle_entry(sx,sy,ex,ey, m->px[k], m->py[k], m->pr[k]);
      if (f >= 0) { int j = nd-1; while (j>=0 && fr[j] > f) { fr[j+1]=fr[j]; id[j+1]=id[j]; j--; } fr[j+1]=f; id[j+1]=k; nd++; }
    }
    double cursor = old_t, success = -1.0;
    for (int j=0;j<nd;j++) {
      if (hf >= 0 && fr[j] >= hf - 1e-10) break;
      double et = old_t + fr[j]*dt;
      task_clock(e, cursor, et); cursor = et; e->t = et;
      serve(e, id[j], et);
      if (all_served(e)) { success = fr[j]; break; }
    }

#define INTERP(F) do { double f_ = clampd((F),0.0,1.0); e->x = sx+(ex-sx)*f_; e->y = sy+(ey-sy)*f_; e->z = sz+(ez-sz)*f_; \
    e->spd = sv+(ev-sv)*f_; e->vz = svz+(evz-svz)*f_; e->tr = str_+(etr-str_)*f_; e->hd = wrap(sh + wrap(eh-sh)*f_); } while (0)

    int stop = 0;
    if (success >= 0) {
      INTERP(success);
      double eff = dt*success;
      if (eff > 1e-15) e->bat = fmax(0.0, sbat - rate*eff);
      e->t = old_t + eff; finish(e, 1); stop = 1;
    } else if (hit.obst >= 0 && htype == 1) {
      double frac = cfrac, et = old_t + frac*dt;
      task_clock(e, cursor, et); INTERP(frac);
      e->t = et; e->bat = fmax(0.0, sbat - rate*dt*frac);
      int same = (e->contact == hit.obst && frac <= 1e-10), destroyed = 0;
      if (!same) {
        double attempted = hypot(ex-sx, ey-sy) * fmax(0.0, 1.0-frac), depth = hit.pen, p, nx, ny;
        int s = static_collision(m, ex, ey, ez, &p, &nx, &ny);
        if (s == hit.obst) depth = fmax(depth, p); else depth = fmax(depth, fmin(RAD, attempted));
        double sev = fmin(1.0, fmax(0.05, depth/RAD));
        if (hit.side == 0) { e->lfac *= (1.0 - 0.75*sev); e->df = fmin(1.0, e->df+sev); }
        else if (hit.side == 2) e->dr = fmin(1.0, e->dr+sev);
        else { e->ds = fmin(1.0, e->ds+sev); e->sign = hit.side == 1 ? 1.0 : -1.0; }
        e->db = fmin(1.0, e->db + sev*0.5);
        destroyed = e->db >= 1.0 || (e->df+e->dr+e->ds+e->db)/4.0 >= 0.85;
        *coll += sev;
      }
      e->spd = 0.0;
      if (same) { e->hd = eh; e->tr = etr; e->vz = evz; }
      e->contact = destroyed ? -1 : hit.obst;
      if (destroyed) { finish(e, 2); stop = 1; }
      else {
        double rem = fmax(0.0, dt*(1.0-frac)), bc = e->bat, post = drain_rate(e), after = -1.0;
        if (bc <= 1e-12) after = 0.0;
        else if (post > 0 && bc <= post*rem + 1e-12) after = fmin(rem, bc/post);
        if (after >= 0) { double tt = et+after; task_clock(e, et, tt); e->t = tt; e->bat = 0.0; finish(e, 4); stop = 1; }
        else {
          double end = old_t+dt; task_clock(e, et, end); e->t = end; e->bat = fmax(0.0, bc - post*rem);
          if (e->t >= TMAX - 1e-12) { finish(e, 5); stop = 1; }
        }
      }
    } else if (htype == 2 || htype == 3) {
      double frac = hf, et = old_t + frac*dt;
      task_clock(e, cursor, et); INTERP(frac); e->t = et;
      e->bat = htype == 3 ? 0.0 : fmax(0.0, sbat - rate*dt*frac);
      finish(e, htype == 2 ? 3 : 4); stop = 1;
    } else {
      double end = old_t + dt; task_clock(e, cursor, end); e->t = end;
      e->bat = fmax(0.0, e->bat - drain_rate(e)*dt);
      if (e->contact >= 0) {
        const Box *o = &B[m->first + e->contact];
        int touching = 0;
        if (0.0 <= ez && ez < o->top) {
          double d = hypot(ex - clampd(ex,o->x0,o->x1), ey - clampd(ey,o->y0,o->y1));
          touching = fabs(d - RAD) <= fmax(1e-6, RAD*1e-5);
        }
        if (!touching) e->contact = -1;
      }
      if (!(RAD <= e->x && e->x <= SIZEX-RAD && RAD <= e->y && e->y <= SIZEY-RAD)) { finish(e, 3); stop = 1; }
      else if (e->bat <= 0.0) { finish(e, 4); stop = 1; }
      else if (e->t >= TMAX - 1e-12) { finish(e, 5); stop = 1; }
    }
    e->dist3d += sqrt((e->x-e->lx)*(e->x-e->lx) + (e->y-e->ly)*(e->y-e->ly) + (e->z-e->lz)*(e->z-e->lz));
    e->lx = e->x; e->ly = e->y; e->lz = e->z;
    if (stop) break;
  }
}

void sim_step(const long long *choice, const float *cmd, int repeat, double *out, int threads) {
  #pragma omp parallel for num_threads(threads) schedule(static) if(threads > 1)
  for (int i=0;i<NE;i++) {
    Env *e = &E[i]; const Map *m = &M[e->map]; double *o = out + (size_t)i*NOUT;
    memset(o, 0, sizeof(double)*NOUT);
    memcpy(e->hist[e->hpos], e->cur, sizeof(e->cur)); e->hpos = (e->hpos+1) % HIST;
    int ch = (int)choice[i], was[NT]; double bat0 = e->bat, dist0 = e->dist3d, wait0 = 0, coll = 0, c[3];
    for (int k=0;k<NT;k++) { was[k] = e->st[k]; wait0 += e->wait[k]; }
    for (int k=0;k<3;k++) { e->prev[k] = cmd[3*i+k]; if (e->prev[k] > 1) e->prev[k]=1; if (e->prev[k] < -1) e->prev[k]=-1; c[k] = e->prev[k]; }
    int aim = (ch >= 0 && ch < NT && e->st[ch]==0) ? ch : -1;
    double before = aim >= 0 ? hypot(m->px[aim]-e->x, m->py[aim]-e->y) : 0.0;
    int all_before = pending_mand_share(e) == 0.0;
    for (int r=0; r<repeat && !e->status; r++) {
      double share = pending_mand_share(e), t0 = e->t;
      tick(e, ch, c, &coll);
      o[0] += share*(e->t - t0);
    }
    double mtot=0, ptot=0, psrv=0, msrv=0, wait1=0, tm=0;
    for (int k=0;k<NT;k++) { ptot += e->prio[k]; if (e->mand[k]) mtot += e->prio[k]; }
    for (int k=0;k<NT;k++) {
      wait1 += e->wait[k];
      if (e->st[k]==1) {
        psrv += e->prio[k];
        if (e->mand[k]) { msrv += e->prio[k]; tm += e->prio[k]*e->stime[k]; }
        if (was[k]==0) { if (e->mand[k]) { o[5] += 1; o[6] += e->prio[k]/mtot; } else o[4] += e->prio[k]/ptot; }
      }
    }
    double mp_ = mtot > 0 ? msrv/mtot : 1.0;
    o[1] = bat0 - e->bat; o[2] = e->dist3d - dist0; o[3] = wait1 - wait0;
    o[7] = (!all_before && pending_mand_share(e) == 0.0) ? 1 : 0;
    o[8] = coll;
    o[9] = aim >= 0 ? before - hypot(m->px[aim]-e->x, m->py[aim]-e->y) : 0.0;
    int done = e->status;
    if (!done && e->cap < TMAX - 1e-9 && e->t >= e->cap - 1e-9) done = 6;
    o[10] = done;
    int all_m = msrv >= mtot - 1e-9;
    o[11] = all_m && !(e->status >= 2 && e->status <= 4);
    o[12] = mp_; o[13] = ptot > 0 ? psrv/ptot : 0; o[14] = all_m && mtot > 0 ? tm/mtot : -1.0;
    o[15] = 1.0 - e->bat; o[16] = e->dist3d; o[17] = wait1;
  }
}

static void lidar(Env *e, double *d) {
  const Map *m = &M[e->map];
  double range = fmin(fmax(LMAX*0.1, LMAX*e->lfac), LMAX), step = 2.0*PI/NR;
  const Box *cand[512]; int nc = 0;
  for (int k=0;k<m->n;k++) {
    const Box *o = &B[m->first+k];
    if (!(0.0 <= e->z && e->z < o->top)) continue;
    double dx = e->x - clampd(e->x,o->x0,o->x1), dy = e->y - clampd(e->y,o->y0,o->y1);
    if (dx*dx + dy*dy > (range+1e-6)*(range+1e-6)) continue;
    if (nc < 512) cand[nc++] = o;
  }
  for (int i=0;i<NR;i++) {
    double best = range;
    if (nc) {
      double a = e->hd + i*step, dx = cos(a), dy = sin(a);
      int px = fabs(dx) < 1e-12, py = fabs(dy) < 1e-12;
      double ix = px ? 0 : 1.0/dx, iy = py ? 0 : 1.0/dy;
      for (int j=0;j<nc;j++) {
        const Box *o = cand[j]; double txn, txx, tyn, tyx;
        if (px) { if (e->x < o->x0 || e->x > o->x1) continue; txn = -INFINITY; txx = INFINITY; }
        else { double t1 = (o->x0-e->x)*ix, t2 = (o->x1-e->x)*ix; txn = t1<t2?t1:t2; txx = t1<t2?t2:t1; }
        if (py) { if (e->y < o->y0 || e->y > o->y1) continue; tyn = -INFINITY; tyx = INFINITY; }
        else { double t1 = (o->y0-e->y)*iy, t2 = (o->y1-e->y)*iy; tyn = t1<t2?t1:t2; tyx = t1<t2?t2:t1; }
        double en = txn>tyn?txn:tyn, ex = txx<tyx?txx:tyx;
        if (en > ex || ex <= 0.0) continue;
        double h = en > 0 ? en : 0;
        if (h <= best) best = h;
      }
    }
    d[i] = best;
  }
}

static float unit(double v) { float f = (float)v; return f > 1.0f ? 1.0f : (f < -1.0f ? -1.0f : f); }

void sim_obs(const int *idx, int n, float *out, int threads) {
  #pragma omp parallel for num_threads(threads) schedule(static) if(threads > 1)
  for (int j=0;j<n;j++) {
    Env *e = &E[idx[j]]; const Map *m = &M[e->map]; float *o = out + (size_t)j*FEAT;
    double d[NR]; lidar(e, d);
    for (int r=0;r<NR;r++) { float v = (float)d[r] / 30.0f; e->cur[r] = v > 1 ? 1 : (v < 0 ? 0 : v); o[r] = e->cur[r]; }
    double c = cos(e->hd), s = sin(e->hd), drift = e->ds*2.0*e->sign;
    double vx = e->spd*c - drift*s, vy = e->spd*s + drift*c;
    o[32] = unit((vx*c + vy*s)/MAXV); o[33] = unit((-vx*s + vy*c)/MAXV); o[34] = unit(e->vz/MAXVZ);
    o[35] = unit((e->z - 5.0)/5.0); o[36] = unit(fmax(0.0,e->bat)); o[37] = unit(fmax(0.0, 1.0-e->db));
    o[38] = unit(e->df); o[39] = unit(e->ds); o[40] = unit(e->dr); o[41] = unit(e->db);
    o[42] = unit(fmax(0.0, fmax(0.0, TMAX - e->t)/TMAX));
    double maxr = 1e-8; for (int k=0;k<NT;k++) if (e->rate[k] > maxr) maxr = e->rate[k];
    for (int k=0;k<NT;k++) {
      float *q = o + 43 + k*11;
      double rx = m->px[k]-e->x, ry = m->py[k]-e->y;
      double bx = rx*c + ry*s, by = -rx*s + ry*c, dist = hypot(rx, ry), br = atan2(by, bx);
      double when = (e->st[k]==1 && e->stime[k] < e->t) ? e->stime[k] : e->t;
      double tension = fmin(100.0, e->tau0[k] + e->rate[k]*fmax(0.0, when - e->act[k]));
      q[0] = unit(cos(br)); q[1] = unit(sin(br)); q[2] = unit(fmin(dist,250.0)/250.0); q[3] = unit(fmin(dist,30.0)/30.0);
      q[4] = unit(clampd(e->prio[k]/5.0, 0, 1)); q[5] = e->mand[k] ? 1 : 0; q[6] = e->st[k]==0 ? 1 : 0;
      q[7] = e->target==k ? 1 : 0; q[8] = unit(clampd(tension/100.0, 0, 1));
      q[9] = unit(clampd(fmax(e->act[k]-e->t, 0.0)/TMAX, 0, 1)); q[10] = unit(clampd(e->rate[k]/maxr, 0, 1));
    }
    for (int k=0;k<3;k++) o[109+k] = e->prev[k];
    for (int h=0;h<NH;h++) memcpy(o + OBS + h*NR, e->hist[(e->hpos - OFFS[h] + 2*HIST) % HIST], sizeof(float)*NR);
  }
}
"""


def compile_sim(build_dir: Path, tag: str = "train") -> ctypes.CDLL:
    build_dir.mkdir(parents=True, exist_ok=True)
    src, lib = build_dir / "sim.c", build_dir / f"sim_{tag}_{os.getpid()}.so"
    src.write_text(C_SOURCE)
    base = ["gcc", "-O3", "-march=native", "-ffp-contract=off", "-shared", "-fPIC", str(src), "-o", str(lib), "-lm"]
    if subprocess.run(base + ["-fopenmp"], capture_output=True).returncode != 0:
        result = subprocess.run(base, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError("gcc failed to build the simulator:\n" + result.stderr)
    dll = ctypes.CDLL(str(lib))
    lib.unlink()  # stays mapped
    return dll


def _ptr(a: np.ndarray, t):
    return a.ctypes.data_as(ctypes.POINTER(t))


def load_maps(split: str) -> list[dict]:
    """Map geometry and tasks, taken from the official Environment."""
    raw, mission = evaluate_local.read_config()
    maps = []
    for seed, diff in load_split(split):
        sim = dict(raw["simulation"])
        drone = evaluate_local.DroneConfig(**sim.pop("drone"))
        lidar = evaluate_local.LidarConfig(**sim.pop("lidar"))
        sim.update(difficulty=diff, drone=drone, lidar=lidar)
        env = Environment(config=evaluate_local.SimulationConfig(**sim), mission_config=mission)
        env.reset(seed=seed)
        ep = env._episode_state()
        points = sorted(ep.world.delivery_points, key=lambda p: p.id)
        tasks = [ep.tasks[p.id] for p in points]
        maps.append({
            "seed": seed, "diff": diff,
            "boxes": np.array([[o.x_min, o.y_min, o.x_max, o.y_max, o.top_z] for o in ep.world.obstacles]),
            "pts": np.array([[p.position.x, p.position.y, p.radius] for p in points]),
            "start": np.array([ep.world.start.x, ep.world.start.y]),
            "tasks": np.array([[t.mandatory, t.priority, t.initial_tension, t.escalation_rate, t.activation_time]
                               for t in tasks], dtype=np.float64),
        })
    return maps


def mirror_map(m: dict, size_y: float = 180.0) -> dict:
    boxes = m["boxes"].copy()
    boxes[:, 1], boxes[:, 3] = size_y - m["boxes"][:, 3], size_y - m["boxes"][:, 1]
    pts, start = m["pts"].copy(), m["start"].copy()
    pts[:, 1], start[1] = size_y - pts[:, 1], size_y - start[1]
    return {**m, "boxes": boxes, "pts": pts, "start": start}


class CSim:
    def __init__(self, dll: ctypes.CDLL, maps: list[dict], n_envs: int, threads: int = 1) -> None:
        self.dll, self.maps, self.n, self.threads = dll, maps, n_envs, threads
        counts = np.array([len(m["boxes"]) for m in maps], dtype=np.int32)
        boxes = np.ascontiguousarray(np.concatenate([m["boxes"] for m in maps]), dtype=np.float64)
        pts = np.ascontiguousarray(np.stack([m["pts"] for m in maps]), dtype=np.float64)
        starts = np.ascontiguousarray(np.stack([m["start"] for m in maps]), dtype=np.float64)
        dll.sim_init(n_envs, len(maps), _ptr(counts, ctypes.c_int), _ptr(boxes, ctypes.c_double),
                     _ptr(pts, ctypes.c_double), _ptr(starts, ctypes.c_double))
        dll.sim_reset.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_double,
                                  ctypes.c_double]
        self.out = np.zeros((n_envs, NOUT))
        self.all = np.arange(n_envs, dtype=np.int32)

    def reset(self, i: int, map_id: int, tasks: np.ndarray, heading: float = 0.0, cap: float = 120.0) -> None:
        tasks = np.ascontiguousarray(tasks, dtype=np.float64)
        self.dll.sim_reset(int(i), int(map_id), _ptr(tasks, ctypes.c_double), heading, cap)

    def step(self, choice: np.ndarray, cmd: np.ndarray, repeat: int) -> np.ndarray:
        choice = np.ascontiguousarray(choice, dtype=np.int64)
        cmd = np.ascontiguousarray(cmd, dtype=np.float32)
        self.dll.sim_step(_ptr(choice, ctypes.c_longlong), _ptr(cmd, ctypes.c_float), repeat,
                          _ptr(self.out, ctypes.c_double), self.threads)
        return self.out

    def obs(self, idx: np.ndarray | None = None) -> np.ndarray:
        idx = self.all if idx is None else np.ascontiguousarray(idx, dtype=np.int32)
        out = np.empty((len(idx), FEAT_DIM), dtype=np.float32)
        self.dll.sim_obs(_ptr(idx, ctypes.c_int), len(idx), _ptr(out, ctypes.c_float), self.threads)
        return out


def check_parity(dll, maps: list[dict], episodes: int = 9, steps: int = 400, seed: int = 0) -> float:
    """Drive the C port and the official Gymnasium V2 env with identical actions; fail loudly on any difference."""
    rng = np.random.default_rng(seed)
    official = DroneRescueTrainingV2Env(split="train")
    sim = CSim(dll, maps, 1)
    spent, count, worst = 0.0, 0, 0.0
    for k in range(episodes):
        map_id = (k % 3) * 25 + int(rng.integers(25))
        m = maps[map_id]
        obs, _ = official.reset(options={"map_seed": m["seed"], "difficulty": m["diff"]})
        sim.reset(0, map_id, m["tasks"])
        bias = np.array([rng.uniform(0.2, 1.0), rng.uniform(-0.15, 0.15), rng.uniform(-0.3, 0.6)])
        choice, cmd = 0, bias.copy()
        for step in range(steps):
            mine = sim.obs()[0, :OBS_DIM]
            diff = float(np.abs(mine - obs).max())
            worst = max(worst, diff)
            if diff > 2e-4:
                bad = np.flatnonzero(np.abs(mine - obs) > 2e-4)[:6]
                raise RuntimeError(f"C simulator differs from official env: map {m['seed']} step {step} "
                                   f"features {bad.tolist()} c={mine[bad]} official={obs[bad]}")
            if step % 25 == 0:
                choice = int(rng.integers(7))
            cmd = np.clip(0.8 * cmd + 0.2 * bias + rng.normal(0, 0.25, 3), -1, 1).astype(np.float32)
            action = np.full(10, -1.0, dtype=np.float32)
            action[6] = -0.5
            action[choice] = 1.0
            action[7:] = cmd
            t0 = time.perf_counter()
            obs, _, term, trunc, info = official.step(action)
            spent += time.perf_counter() - t0
            count += 1
            out = sim.step(np.array([choice]), cmd[None], 1)[0]
            if (term or trunc) != (out[10] > 0):
                raise RuntimeError(f"C simulator termination differs: map {m['seed']} step {step} "
                                   f"official={info['episode_status']} c={STATUS.get(int(out[10]), 'RUNNING')}")
            if term or trunc:
                state = official._episode_state()
                ref = np.array([1 - state.drone.battery, state.travel_distance_3d,
                                sum(t.accumulated_waiting_cost for t in state.tasks.values())])
                if info["episode_status"] != STATUS[int(out[10])] or not np.allclose(out[15:18], ref, rtol=1e-6, atol=1e-6):
                    raise RuntimeError(f"C simulator end state differs on map {m['seed']}: {out[15:18]} vs {ref}")
                break
    official.close()
    print(f"[check] C simulator matches the official env on {episodes} episodes / {count} steps "
          f"(max feature difference {worst:.1e})", flush=True)
    return count / spent


def bench_sim(dll, maps, repeat: int) -> float:
    n = 256
    sim = CSim(dll, maps, n, 1)
    rng = np.random.default_rng(1)
    for i in range(n):
        sim.reset(i, i % len(maps), maps[i % len(maps)]["tasks"])
    choice = rng.integers(0, 7, n)
    cmd = rng.uniform(-1, 1, (n, 3)).astype(np.float32)
    cmd[:, 0] = 0.3
    t0, ticks = time.perf_counter(), 0
    while time.perf_counter() - t0 < 1.0:
        out = sim.step(choice, cmd, repeat)
        sim.obs()
        ticks += n * repeat
        for i in np.flatnonzero(out[:, 10]):
            sim.reset(i, int(rng.integers(len(maps))), maps[int(i) % len(maps)]["tasks"])
    return ticks / (time.perf_counter() - t0)


# --------------------------------------------------------------------------------------------- evaluation
_EVAL: dict = {}


def _eval_init() -> None:
    torch.set_num_threads(1)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    original = evaluate_local.score_episode

    def capture(record, result, *a, **k):
        _EVAL["record"], _EVAL["result"] = record, result
        return original(record, result, *a, **k)

    evaluate_local.score_episode = capture  # evaluate_one is reused unchanged; this only records its inputs
    _EVAL["agent"] = evaluate_local.load_agent(AGENT_FILE)
    _EVAL["config"] = evaluate_local.read_config()


def _eval_one(job):
    weights_dir, seed, diff = job
    _EVAL["agent"].WEIGHTS_DIR = Path(weights_dir)
    raw, mission = _EVAL["config"]
    ok, j, status = evaluate_local.evaluate_one(_EVAL["agent"], raw, mission, seed, diff)
    record, result = _EVAL["record"], _EVAL["result"]
    terms = None
    if ok:
        cfg = scoring.ScoreConfig.from_record(record)
        norm = scoring.normalized_terms(scoring.metrics_from_evaluation(record, result), cfg)
        terms = [w * t for w, t in zip(cfg.weights, norm)]
    return seed, diff, ok, j, status, terms


def _eval_init_background() -> None:
    os.nice(10)
    _eval_init()


def official_jobs(weights_dir: Path) -> list:
    return [(str(weights_dir), seed, diff) for seed, diff in load_split("val")]


def summarise(rows: list) -> dict:
    """rows: (seed, difficulty, feasible, J, status, weighted terms or None)."""
    feasible = [r for r in rows if r[2]]
    return {
        "J": statistics.fmean(r[3] for r in rows),
        "feas": len(feasible) / len(rows),
        "by_diff": {d: (statistics.fmean(r[3] for r in rows if r[1] == d),
                        statistics.fmean(float(r[2]) for r in rows if r[1] == d)) for d in DIFFS},
        "terms": {name: (statistics.fmean(r[5][k] for r in feasible) if feasible else float("nan"))
                  for k, name in enumerate(scoring.TERMS)},
        "status": dict(Counter(r[4] for r in rows)),
    }


def fast_eval(net, sim: "CSim", repeat: int, device: str) -> dict:
    """Deterministic rollout of every val map in the C simulator, scored with the repo's scoring functions."""
    n = len(sim.maps)
    for i, m in enumerate(sim.maps):
        sim.reset(i, i, m["tasks"])
    obs, done, last = sim.obs(), np.zeros(n, bool), np.zeros((n, NOUT))
    for _ in range(1200 // repeat + 2):
        with torch.inference_mode():
            choice, u, *_ = act(net, torch.from_numpy(obs).to(device), greedy=True)
        out = sim.step(choice.cpu().numpy(), torch.tanh(u).cpu().numpy(), repeat)
        new = (out[:, 10] > 0) & ~done
        last[new] = out[new]
        done |= new
        if done.all():
            break
        obs = sim.obs()
    assert done.all(), "val episode did not finish"
    cfg, rows = scoring.ScoreConfig(), []
    for m, row in zip(sim.maps, last):
        ok = bool(row[11])
        metrics = scoring.EpisodeMetrics(ok, float(row[13]), float(row[14]) if ok else None, float(row[15]),
                                         float(row[16]), float(row[17]), float(row[12]))
        terms = [w * t for w, t in zip(cfg.weights, scoring.normalized_terms(metrics, cfg))] if ok else None
        rows.append((m["seed"], m["diff"], ok, scoring.score(metrics, cfg), STATUS[int(row[10])], terms))
    return summarise(rows)


def describe(res: dict) -> str:
    return (f"J {res['J']:.4f} | feasible {res['feas']:.0%} | "
            + " ".join(f"{d}: J {j:.3f} feas {f:.0%}" for d, (j, f) in res["by_diff"].items())
            + " | weighted terms of feasible runs: " + " ".join(f"{k} {v:.3f}" for k, v in res["terms"].items())
            + f" | {res['status']}")


# --------------------------------------------------------------------------------------------- PPO helpers
class RunningNorm:
    """Running mean/variance; task columns are pooled over the six slots so the model stays slot-symmetric."""

    def __init__(self) -> None:
        self.n, self.mean, self.m2 = 0.0, np.zeros(FEAT_DIM), np.zeros(FEAT_DIM)

    def update(self, x: np.ndarray) -> None:
        n, mean, var = len(x), x.mean(0, dtype=np.float64), x.var(0, dtype=np.float64)
        block = x[:, 43:109].reshape(-1, 11)
        mean[43:109] = np.tile(block.mean(0, dtype=np.float64), 6)
        var[43:109] = np.tile(block.var(0, dtype=np.float64), 6)
        total = self.n + n
        delta = mean - self.mean
        self.mean += delta * n / total
        self.m2 += var * n + delta**2 * self.n * n / total
        self.n = total

    def load_into(self, net) -> None:
        std = np.sqrt(self.m2 / max(self.n, 1.0))
        net.obs_mean.copy_(torch.as_tensor(self.mean, dtype=torch.float32))
        net.obs_std.copy_(torch.as_tensor(np.maximum(std, 0.1), dtype=torch.float32))


class ReturnScale:
    """Divide rewards by the running std of the discounted return (never amplifies: std is floored at 1)."""

    def __init__(self, n_envs: int, gamma: float) -> None:
        self.gamma, self.ret = gamma, np.zeros(n_envs)
        self.n, self.mean, self.m2 = 1e-4, 0.0, 1e-4

    def __call__(self, reward: np.ndarray, done: np.ndarray) -> np.ndarray:
        self.ret = self.ret * self.gamma + reward
        n, mean, var = len(reward), self.ret.mean(), self.ret.var()
        total = self.n + n
        delta = mean - self.mean
        self.mean += delta * n / total
        self.m2 += var * n + delta**2 * self.n * n / total
        self.n = total
        self.ret[done] = 0.0
        return np.clip(reward / self.std, -10.0, 10.0)

    @property
    def std(self) -> float:
        return max(math.sqrt(self.m2 / self.n), 1.0)

    def state(self):
        return (self.n, self.mean, self.m2)


def gae(rewards, values, last_value, dones, gamma, lam=0.95):
    adv = np.zeros_like(rewards)
    running, next_value = 0.0, last_value
    for t in range(len(rewards) - 1, -1, -1):
        alive = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * alive - values[t]
        running = delta + gamma * lam * alive * running
        adv[t] = running
        next_value = values[t]
    return adv, adv + values


def act(net, obs: torch.Tensor, greedy: bool = False):
    z = net.encode(obs)
    logp_all = torch.log_softmax(net.logits(z), 1)
    if greedy:
        choice = logp_all.argmax(1)
    else:
        noise = -torch.log(-torch.log(torch.rand_like(logp_all).clamp(1e-9, 1 - 1e-7)))
        choice = (logp_all + noise).argmax(1)
    task = net.chosen(z, choice)
    mean = net.command_mean(z, task)
    std = net.log_std.exp()
    u = mean if greedy else mean + std * torch.randn_like(mean)
    logp_u = (-0.5 * ((u - mean) / std) ** 2 - net.log_std).sum(1)
    return (choice, u, logp_all.gather(1, choice[:, None])[:, 0], logp_u,
            net.value_task(z), net.value_ctrl(z, task))


def ppo_update(net, opt, data, args, entropy: float, rng: np.random.Generator) -> dict:
    obs, choice, u, logp_a, logp_u, adv_t, adv_c, ret_t, ret_c = data
    n = len(obs)
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-6)
    adv_c = (adv_c - adv_c.mean()) / (adv_c.std() + 1e-6)
    stats, count = Counter(), 0
    for _ in range(args.epochs):
        order = torch.from_numpy(rng.permutation(n)).to(obs.device)
        for start in range(0, n - args.minibatch + 1, args.minibatch):
            i = order[start:start + args.minibatch]
            z = net.encode(obs[i])
            logp_all = torch.log_softmax(net.logits(z), 1)
            new_a = logp_all.gather(1, choice[i][:, None])[:, 0]
            task = net.chosen(z, choice[i])
            mean = net.command_mean(z, task)
            std = net.log_std.exp()
            new_u = (-0.5 * ((u[i] - mean) / std) ** 2 - net.log_std).sum(1)
            ratio_a, ratio_u = (new_a - logp_a[i]).exp(), (new_u - logp_u[i]).exp()
            pg_a = -torch.min(ratio_a * adv_t[i], ratio_a.clamp(0.8, 1.2) * adv_t[i]).mean()
            pg_u = -torch.min(ratio_u * adv_c[i], ratio_u.clamp(0.8, 1.2) * adv_c[i]).mean()
            v_loss = ((net.value_task(z) - ret_t[i]) ** 2).mean() + ((net.value_ctrl(z, task) - ret_c[i]) ** 2).mean()
            ent_a = -(logp_all.exp() * logp_all).sum(1).mean()
            ent_u = (net.log_std + 0.5 * math.log(2 * math.pi * math.e)).sum()
            loss = pg_a + pg_u + 0.25 * v_loss - entropy * (ent_a + 0.3 * ent_u)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
            with torch.no_grad():
                net.log_std.clamp_(-2.0, 0.0)
                net.stick.clamp_(0.0, 8.0)
                kl = float(((ratio_u - 1) - (new_u - logp_u[i])).mean())
            stats.update(v=v_loss.item() / 2, ent=ent_a.item(), kl=kl)
            count += 1
    return {k: v / max(count, 1) for k, v in stats.items()}


def bench_learner(hidden: int, device: str) -> float:
    """Training samples per second for one epoch (forward + backward + step)."""
    net = Net(hidden).to(device)
    opt = torch.optim.Adam(net.parameters(), 1e-4)
    size = 2048
    x = torch.rand(size, FEAT_DIM, device=device)
    x[:, agent_mod.TASK0 + agent_mod.F_PENDING::agent_mod.TASK_DIM] = 1.0
    zeros = torch.zeros(size, device=device)
    data = (x, torch.zeros(size, dtype=torch.long, device=device), torch.zeros(size, 3, device=device),
            zeros, zeros, torch.randn(size, device=device), torch.randn(size, device=device), zeros, zeros)
    args = argparse.Namespace(epochs=1, minibatch=size)
    ppo_update(net, opt, data, args, 0.0, np.random.default_rng(0))
    t0, done = time.perf_counter(), 0
    while time.perf_counter() - t0 < 1.5:
        ppo_update(net, opt, data, args, 0.0, np.random.default_rng(0))
        done += size
    return done / (time.perf_counter() - t0)


# --------------------------------------------------------------------------------------------- training
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="PPO training for HAICK26 Rescue Run")
    p.add_argument("--minutes", type=float, default=120.0, help="wall-clock budget of this invocation")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--batch", type=int, default=0, help="decisions per update; 0 = choose from benchmark")
    p.add_argument("--update-seconds", type=float, default=10.0, help="target PPO update time when --batch 0")
    p.add_argument("--minibatch", type=int, default=2048)
    p.add_argument("--rollout", type=int, default=128, help="decisions per env per update")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--out", type=Path, default=Path("runs/a"))
    p.add_argument("--eval-every", type=int, default=10, help="updates between val evaluations")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--init-from", type=Path, default=None)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--entropy", type=float, default=0.01, help="start value, annealed to 1/10")
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--gamma", type=float, default=0.995, help="per decision (0.3 s)")
    p.add_argument("--repeat", type=int, default=3, help="simulator steps per decision")
    p.add_argument("--progress", type=float, default=0.01, help="controller shaping per metre toward chosen task")
    p.add_argument("--augment", type=int, default=1)
    p.add_argument("--polish", type=float, default=1.0,
                   help="second shaping phase: final weight on the J cost terms (1 = off); progress shaping fades out")
    p.add_argument("--official", type=int, default=1, help="0 = skip the slow official-evaluator checks")
    p.add_argument("--stage", type=int, default=None, help="force the starting curriculum stage (0, 1, 2)")
    return p.parse_args(argv)


def atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def export_weights(net, args, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    atomic_save({"model": state, "hidden": args.hidden, "repeat": args.repeat, "offsets": list(OFFSETS)},
                directory / "policy.pt")


def main() -> int:
    args = parse_args()
    out: Path = args.out
    latest = out / "latest.pt"
    if latest.exists() and not args.resume:
        print(f"{latest} exists: pass --resume to continue it, or choose another --out", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    start_time = time.time()
    logfile = (out / "log.txt").open("a")

    def log(msg: str) -> None:
        print(msg, flush=True)
        logfile.write(msg + "\n")
        logfile.flush()

    ckpt = None
    if args.resume and latest.exists():
        ckpt = torch.load(latest, map_location="cpu", weights_only=False)
    init = torch.load(args.init_from, map_location="cpu", weights_only=False) if args.init_from and not ckpt else None
    for source in (ckpt, init):
        if source:
            args.hidden, args.repeat = source["args"]["hidden"], source["args"]["repeat"]

    torch.set_num_threads(max(1, args.workers))
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    log(f"[start] {' '.join(sys.argv[1:])} | cpus {os.cpu_count()} | hidden {args.hidden} | repeat {args.repeat}")
    train_maps = load_maps("train")
    dll = compile_sim(out / "_sim")
    official_sps = check_parity(dll, train_maps, seed=args.seed)
    sim_sps = bench_sim(dll, train_maps, args.repeat)
    learn_rate = bench_learner(args.hidden, args.device)
    log(f"[bench] official env {official_sps:,.0f} steps/s/core | C simulator {sim_sps:,.0f} steps/s/core | "
        f"learner {learn_rate:,.0f} samples/s/epoch with {args.workers} threads")

    T = args.rollout
    if args.batch <= 0:
        if ckpt:
            args.batch = ckpt["args"]["batch"]
        else:
            args.batch = int(np.clip(learn_rate * args.update_seconds / args.epochs, 32768, 196608))
    N = max(8, args.batch // T)
    args.batch = N * T
    args.minibatch = min(args.minibatch, args.batch)
    log(f"[batch] {args.batch:,} decisions per update = {N} envs x {T} decisions; minibatch {args.minibatch}, "
        f"{args.epochs} epochs; expected update about {args.batch * args.epochs / learn_rate:.0f} s")

    maps = train_maps + [mirror_map(m) for m in train_maps] if args.augment else train_maps
    pools = {d: [i for i, m in enumerate(maps) if m["diff"] == d] for d in DIFFS}
    sim = CSim(dll, maps, N, max(1, args.workers))

    net = Net(args.hidden).to(args.device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)
    norm = RunningNorm()
    scale_t, scale_c = ReturnScale(N, args.gamma), ReturnScale(N, args.gamma)
    update, decisions, stage, prior_elapsed = 0, 0, 0, 0.0
    best = {"J": float("inf"), "feas": 0.0, "update": -1}
    source = ckpt or init
    if source:
        net.load_state_dict(source["model"])
        norm.n, norm.mean, norm.m2 = source["norm"]
        scale_t.n, scale_t.mean, scale_t.m2 = source["scales"][0]
        scale_c.n, scale_c.mean, scale_c.m2 = source["scales"][1]
        stage = source["stage"]
    if ckpt:
        opt.load_state_dict(ckpt["opt"])
        update, decisions, best, prior_elapsed = ckpt["update"], ckpt["decisions"], ckpt["best"], ckpt["elapsed"]
        torch.set_rng_state(ckpt["torch_rng"])
        rng.bit_generator.state = ckpt["numpy_rng"]
        log(f"[resume] update {update}, {decisions:,} decisions, stage {stage}, best val J {best['J']:.4f}")
    if init:
        log(f"[init] weights and normalizer from {args.init_from} (fresh optimizer), stage {stage}")
    if args.stage is not None:
        stage = args.stage
    log(f"[model] {sum(p.numel() for p in net.parameters()):,} parameters")

    val_sim = CSim(compile_sim(out / "_sim", "val"), load_maps("val"), 30, 1)
    spawn = mp.get_context("spawn")
    eval_procs = max(1, min(args.workers, os.cpu_count() or 1))
    background = spawn.Pool(max(1, args.workers // 4), initializer=_eval_init_background) if args.official else None
    pending = None  # (update, fast J, one AsyncResult per val map) of the official check in flight
    official: dict = {}

    env_diff = [""] * N

    def reset_env(i: int) -> None:
        diffs = STAGE_DIFFS[stage]
        diff = diffs[rng.integers(len(diffs))]
        map_id = pools[diff][rng.integers(len(pools[diff]))]
        tasks, heading = maps[map_id]["tasks"], 0.0
        if args.augment:
            tasks = tasks.copy()
            tasks[:, 0] = 0
            tasks[rng.choice(6, 2, replace=False), 0] = 1
            tasks[:, 1] = rng.integers(1, 6, 6)
            tasks[:, 2], tasks[:, 3], tasks[:, 4] = rng.uniform(0, 10, 6), rng.uniform(.5, 1.5, 6), rng.uniform(5, 20, 6)
            heading = rng.uniform(-math.pi, math.pi) if rng.random() < 0.5 else 0.0
        sim.reset(i, map_id, tasks, heading, STAGE_CAP[stage])
        env_diff[i] = diff

    for i in range(N):
        reset_env(i)
    obs = sim.obs()

    buf_obs = np.empty((T, N, FEAT_DIM), np.float32)
    buf_choice, buf_u = np.empty((T, N), np.int64), np.empty((T, N, 3), np.float32)
    buf_la, buf_lu, buf_vt, buf_vc, buf_rt, buf_rc, buf_done = (np.empty((T, N), np.float32) for _ in range(7))

    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))

    feas_window = {d: deque(maxlen=300) for d in DIFFS}
    w_c, w_t, w_e, w_d, w_u = scoring.DEFAULT_WEIGHTS
    deadline = start_time + args.minutes * 60.0
    # time kept free for the final official check (about 36,000 official env steps), at most 10% of the budget
    reserve = min(1.3 * 36000.0 / (official_sps * eval_procs), 0.1 * args.minutes * 60.0) if args.official else 0.0
    history: list[dict] = []
    official_dir = out / "official_weights"

    def checkpoint() -> dict:
        return {"model": {k: v.cpu() for k, v in net.state_dict().items()}, "opt": opt.state_dict(),
                "norm": (norm.n, norm.mean, norm.m2), "scales": (scale_t.state(), scale_c.state()),
                "update": update, "decisions": decisions, "stage": stage, "best": best,
                "elapsed": prior_elapsed + time.time() - start_time, "torch_rng": torch.get_rng_state(),
                "numpy_rng": rng.bit_generator.state,
                "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}}

    def run_eval() -> None:
        nonlocal best
        t0 = time.time()
        res = fast_eval(net, val_sim, args.repeat, args.device)
        better = res["J"] < best["J"] - 1e-9 or (abs(res["J"] - best["J"]) <= 1e-9 and res["feas"] > best["feas"])
        if better:
            best = {"J": res["J"], "feas": res["feas"], "update": update, "by_diff": res["by_diff"],
                    "terms": res["terms"], "status": res["status"]}
            atomic_save(checkpoint(), out / "best.pt")
            export_weights(net, args, out / "best_weights")
        history.append({"update": update, "J": res["J"], "feas": res["feas"]})
        log(f"[val] update {update} | {describe(res)} | {time.time() - t0:.1f} s"
            + ("  <- new best, exported best_weights/" if better else ""))
        write_results()

    def record_official(at_update: int, fast_j: float, rows: list) -> None:
        nonlocal official
        res = summarise(rows)
        official = {"update": at_update, "J": res["J"], "feas": res["feas"], "by_diff": res["by_diff"],
                    "status": res["status"]}
        log(f"[official] weights of update {at_update} | {describe(res)}")
        if abs(res["J"] - fast_j) > 0.01:
            log(f"[warning] official val J {res['J']:.4f} differs from fast val J {fast_j:.4f}; trust the official one")
        write_results()

    def poll_official() -> None:
        nonlocal pending
        if pending and all(r.ready() for r in pending[2]):
            record_official(pending[0], pending[1], [r.get() for r in pending[2]])
            pending = None
        if args.official and not pending and best["update"] >= 0 and official.get("update") != best["update"]:
            official_dir.mkdir(exist_ok=True)
            shutil.copyfile(out / "best_weights" / "policy.pt", official_dir / "policy.pt")
            pending = (best["update"], best["J"],
                       [background.apply_async(_eval_one, (job,)) for job in official_jobs(official_dir)])

    def write_results() -> None:
        (out / "results.json").write_text(json.dumps({
            "best_val_J": best["J"] if math.isfinite(best["J"]) else None, "feasibility_rate": best["feas"],
            "best_update": best["update"], "update": update, "decisions": decisions, "stage": stage,
            "best": best if math.isfinite(best["J"]) else None, "official": official or None, "history": history,
            "args": checkpoint()["args"]}, indent=2, default=float))

    update_seconds = 0.0
    while not stop["flag"] and time.time() + update_seconds + reserve + 5 < deadline:
        t_iter = time.time()
        frac = min(1.0, (prior_elapsed + time.time() - start_time) / (prior_elapsed + args.minutes * 60.0))
        # time-based floor so short runs still reach every difficulty
        floor = 2 if frac > 0.45 else (1 if frac > 0.25 else 0)
        if floor > stage:
            stage = floor
            log(f"[curriculum] stage {stage} {STAGE_DIFFS[stage]} cap {STAGE_CAP[stage]:.0f} s (time floor)")
        lr = args.lr * (1.0 - 0.9 * frac)
        for group in opt.param_groups:
            group["lr"] = lr
        entropy = args.entropy * (1.0 - 0.9 * frac)
        if norm.n:
            norm.load_into(net)

        # second shaping phase: from 25% to 60% of the budget, fade the progress reward out and weigh J's costs more
        ramp = min(1.0, max(0.0, (frac - 0.25) / 0.35)) if args.polish > 1.0 and stage == 2 else 0.0
        eff, progress = 1.0 + (args.polish - 1.0) * ramp, args.progress * (1.0 - ramp)
        ends, served, ep_j, n_eps = Counter(), [], [], 0
        for t in range(T):
            buf_obs[t] = obs
            with torch.inference_mode():
                choice, u, la, lu, vt, vc = act(net, torch.from_numpy(obs).to(args.device))
                cmd = torch.tanh(u)
            buf_choice[t], buf_u[t] = choice.cpu().numpy(), u.cpu().numpy()
            buf_la[t], buf_lu[t] = la.cpu().numpy(), lu.cpu().numpy()
            buf_vt[t], buf_vc[t] = vt.cpu().numpy(), vc.cpu().numpy()
            o = sim.step(buf_choice[t], cmd.cpu().numpy(), args.repeat)

            done_code = o[:, 10].astype(np.int64)
            done = done_code > 0
            reward = -eff * (w_t * o[:, 0] / 120.0 + w_e * o[:, 1] + w_d * o[:, 2] / 1440.0 + w_u * o[:, 3] / 72000.0)
            reward += 1.0 * o[:, 5] + 0.5 * o[:, 6] + 2.0 * eff * w_c * o[:, 4] + 1.5 * o[:, 7] - 0.3 * o[:, 8]
            failed = (done_code >= 2) & (done_code <= 4)
            complete = o[:, 12] >= 1.0 - 1e-9
            reward -= (1.0 + ramp) * np.where(failed, 1.5 + 2.0 * complete, 0.0)  # failing must stay far worse than costs
            reward -= np.where((done_code == 5) & ~complete, 0.5, 0.0)
            buf_rt[t] = scale_t(reward, done)
            buf_rc[t] = scale_c(reward + progress * o[:, 9], done)
            buf_done[t] = done

            idx = np.flatnonzero(done)
            if len(idx):
                capped = idx[done_code[idx] == 6]
                if len(capped):  # curriculum cap is a truncation: bootstrap from the value of the last state
                    with torch.inference_mode():
                        *_, tvt, tvc = act(net, torch.from_numpy(sim.obs(capped)).to(args.device))
                    buf_rt[t, capped] += args.gamma * tvt.cpu().numpy()
                    buf_rc[t, capped] += args.gamma * tvc.cpu().numpy()
                for i in idx:
                    row = o[i]
                    feasible = bool(row[11])
                    metrics = scoring.EpisodeMetrics(feasible, float(row[13]), float(row[14]) if feasible else None,
                                                     float(row[15]), float(row[16]), float(row[17]), float(row[12]))
                    ep_j.append(scoring.score(metrics))
                    served.append(float(row[12]))
                    feas_window[env_diff[i]].append(feasible)
                    ends[STATUS[int(row[10])]] += 1
                    n_eps += 1
                    reset_env(i)
            obs = sim.obs()
        with torch.inference_mode():
            *_, last_vt, last_vc = act(net, torch.from_numpy(obs).to(args.device))
        adv_t, ret_t = gae(buf_rt, buf_vt, last_vt.cpu().numpy(), buf_done, args.gamma)
        adv_c, ret_c = gae(buf_rc, buf_vc, last_vc.cpu().numpy(), buf_done, args.gamma)
        roll_seconds = time.time() - t_iter

        def flat(a):
            return torch.from_numpy(a.reshape((T * N,) + a.shape[2:])).to(args.device)

        data = tuple(flat(a) for a in (buf_obs, buf_choice, buf_u, buf_la, buf_lu, adv_t, adv_c, ret_t, ret_c))
        stats = ppo_update(net, opt, data, args, entropy, rng)
        norm.update(buf_obs.reshape(-1, FEAT_DIM))
        update += 1
        decisions += T * N
        update_seconds = time.time() - t_iter

        rates = {d: (sum(w) / len(w) if w else 0.0) for d, w in feas_window.items()}
        log(f"[u {update}] {(time.time() - start_time) / 60:.1f} min | {decisions / 1e6:.2f}M decisions "
            f"({T * N * args.repeat / update_seconds:,.0f} sim steps/s; rollout {roll_seconds:.1f} s, total "
            f"{update_seconds:.1f} s) | stage {stage} | train eps {n_eps} J {np.mean(ep_j) if ep_j else float('nan'):.3f} "
            f"mand {np.mean(served) if served else 0:.2f} feas e/m/h "
            f"{rates['easy']:.0%}/{rates['medium']:.0%}/{rates['hard']:.0%} | {dict(ends)} | ent {stats['ent']:.2f} "
            f"cost-weight {eff:.1f} std {net.log_std.exp().mean().item():.2f} stick {net.stick.item():.1f} kl {stats['kl']:.4f} v {stats['v']:.3f}")

        promote = (stage == 0 and len(feas_window["easy"]) >= 200 and rates["easy"] > 0.70) or (
            stage == 1 and len(feas_window["medium"]) >= 200 and rates["easy"] > 0.70 and rates["medium"] > 0.60)
        if promote:
            stage += 1
            log(f"[curriculum] stage {stage} {STAGE_DIFFS[stage]} cap {STAGE_CAP[stage]:.0f} s")

        if update % args.eval_every == 0:
            norm.load_into(net)
            run_eval()
            atomic_save(checkpoint(), latest)
        elif update % 10 == 0:
            atomic_save(checkpoint(), latest)
        poll_official()

    if norm.n:
        norm.load_into(net)
    log("[stop] final evaluation")
    if not history or history[-1]["update"] != update:
        run_eval()
    atomic_save(checkpoint(), latest)
    finished: list = []  # val maps the background check already flew with the best weights
    if pending and all(r.ready() for r in pending[2]):
        record_official(pending[0], pending[1], [r.get() for r in pending[2]])
    elif pending and pending[0] == best["update"]:
        finished = [r.get() for r in pending[2] if r.ready()]
    if background:
        background.terminate()
        background.join()
    if args.official and official.get("update") != best["update"] and not stop["flag"]:
        have = {row[0] for row in finished}
        jobs = [j for j in official_jobs(out / "best_weights") if j[1] not in have]
        log(f"[official] final check of the best weights: {len(jobs)} of 30 maps left, {eval_procs} processes, "
            f"about {len(jobs) * 1200 / (official_sps * eval_procs) / 60:.0f} min at most (Ctrl-C to skip)")
        signal.signal(signal.SIGINT, signal.default_int_handler)
        try:
            with spawn.Pool(eval_procs, initializer=_eval_init) as pool:
                record_official(best["update"], best["J"], finished + pool.map(_eval_one, jobs, chunksize=1))
        except KeyboardInterrupt:
            log("[official] skipped")
    write_results()
    shutil.rmtree(official_dir, ignore_errors=True)
    shutil.rmtree(out / "_sim", ignore_errors=True)
    log(f"[done] {update} updates, {decisions:,} decisions | best val J {best['J']:.4f} feasible {best['feas']:.0%} "
        f"(update {best['update']})"
        + (f", official {official['J']:.4f}" if official.get("update") == best["update"] else "")
        + f" | package with: bash train/package.sh {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
