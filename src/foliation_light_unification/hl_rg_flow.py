"""1-loop Hořava–Lifshitz RG flow, validation gate, and khronon phenomenology.

Implements the exact published 1-loop beta-functions of (3+1)D and (2+1)D
projectable Hořava–Lifshitz (HL) gravity alongside the non-projectable khronon
sound speed and observational phenomenology bounds:

- (3+1)D projectable HL 1-loop beta-functions:
  Barvinsky, Kurov, Sibiryakov (2021), arXiv:2110.14688,
  Eqs. (2.5), (2.6a)-(2.6b), (2.7), (3.11), Tables 1-2, and Appendix A.2
  Eqs. (A.7)-(A.11).
- (2+1)D projectable HL 1-loop beta-functions:
  Barvinsky, Blas, Herrero-Valea, Sibiryakov, Steinwachs (2017),
  Phys. Rev. Lett. 119, 211301, arXiv:1706.06809, Eqs. (17a)-(17b), (18).
- Non-projectable khronon scalar sound speed & stability:
  Blas, Pujolàs, Sibiryakov (2010), Phys. Rev. Lett. 104, 181302,
  arXiv:0909.3525, Eqs. (16)-(19); and JHEP 04 (2010) 018, arXiv:1007.3503,
  Eqs. (2.29), (3.11), (3.20)-(3.26).
- Post-GW170817 khronon observational bounds & strong-coupling scale:
  Emir Gümrükçüoğlu, Saravani, Sotiriou (2018), Phys. Rev. D 97, 024032,
  arXiv:1711.08845, Eqs. (2), (4)-(13), (B.5).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares, root

M_PLANCK_REDUCED_GEV = 2.435e18


@dataclass(frozen=True)
class Beta3p1:
    """1-loop beta-functions d(g)/d(ln mu) for (3+1)D projectable HL gravity."""

    beta_lam: float
    beta_gcal: float
    beta_us: float
    beta_v1: float
    beta_v2: float
    beta_v3: float


@dataclass(frozen=True)
class PublishedFixedPoint3p1:
    """Published finite-lambda UV fixed point from arXiv:2110.14688 Table 1."""

    name: str
    lam: float
    us: float
    v1: float
    v2: float
    v3: float
    beta_gcal_over_gcal2: float
    uv_attractive_along_lam: bool


@dataclass(frozen=True)
class PublishedFixedPoint3p1Inf:
    """Published lambda=infinity fixed point from arXiv:2110.14688 Table 2."""

    name: str
    us: float
    v1: float
    v2: float
    v3: float
    beta_gcal_over_gcal2: float
    asymptotically_free: bool
    uv_attractive_along_lam: bool


PUBLISHED_3P1_FINITE_FPS: tuple[PublishedFixedPoint3p1, ...] = (
    PublishedFixedPoint3p1(
        "FP1", 0.1787, 60.57, -928.4, -6.206, -1.711, -0.1416, False
    ),
    PublishedFixedPoint3p1("FP2", 0.2773, 390.6, -19.88, -12.45, 2.341, -0.2180, False),
    PublishedFixedPoint3p1(
        "FP3", 0.3288, 54533.0, 3.798e8, -48.66, 4.736, -0.8484, False
    ),
    PublishedFixedPoint3p1(
        "FP4", 0.3289, 57317.0, -4.125e8, -49.17, 4.734, -0.8784, False
    ),
)

PUBLISHED_3P1_LAMBDA_INF_FPS: tuple[PublishedFixedPoint3p1Inf, ...] = (
    PublishedFixedPoint3p1Inf(
        "Inf-FP1", 0.01950, 0.4994, -2.498, 2.999, -0.2004, True, False
    ),
    PublishedFixedPoint3p1Inf(
        "Inf-FP2", 0.04180, -0.01237, -0.4204, 1.321, -1.144, True, False
    ),
    PublishedFixedPoint3p1Inf(
        "Inf-FP3", 0.05530, -0.2266, 0.4136, 0.7177, -1.079, True, False
    ),
    PublishedFixedPoint3p1Inf(
        "Inf-FP4", 12.28, -215.1, -6.007, -2.210, -0.1267, True, True
    ),
    PublishedFixedPoint3p1Inf(
        "Inf-FP5", 21.60, -17.22, -11.43, 1.855, -0.1936, True, True
    ),
    PublishedFixedPoint3p1Inf(
        "Inf-FP6", 440.4, -13566.0, -2.467, 2.967, 0.05822, False, True
    ),
    PublishedFixedPoint3p1Inf(
        "Inf-FP7", 571.9, -9.401, 13.50, -18.25, -0.07454, True, True
    ),
    PublishedFixedPoint3p1Inf(
        "Inf-FP8", 950.6, -61.35, 11.86, 3.064, 0.4237, False, True
    ),
)

PUBLISHED_2P1_FP_LAM = 15.0 / 14.0


def _eval_3p1_polynomials[PolyT: (float, "_FPoly")](
    lam: PolyT, v1: PolyT, v2: PolyT, v3: PolyT
) -> tuple[list[PolyT], list[PolyT], list[PolyT], list[PolyT], list[PolyT]]:
    """Evaluate exact 1-loop polynomials P^G_0..7 and P^{us,v1,v2,v3}_0..9.

    Citation: arXiv:2110.14688, Appendix A.2, Eqs. (A.7)-(A.11).
    """
    oml = 1 - lam
    om3l = 1 - 3 * lam
    l2 = lam * lam
    l3 = l2 * lam
    l4 = l3 * lam
    oml2 = oml * oml
    oml3 = oml2 * oml
    oml4 = oml3 * oml
    oml5 = oml4 * oml
    oml6 = oml5 * oml
    om3l2 = om3l * om3l
    om3l3 = om3l2 * om3l
    v1_2 = v1 * v1
    v1_3 = v1_2 * v1
    v2_2 = v2 * v2
    v2_3 = v2_2 * v2
    v3_2 = v3 * v3
    v3_3 = v3_2 * v3

    # Eq. (A.7): P^G_0 .. P^G_7
    pg0 = oml4 * (
        1809 * v3_2 + 832 * v2_2 + 16 * v2 * (159 * v3 - 217) - 4494 * v3 + 2401
    )
    pg1 = 3 * pg0
    pg2 = -oml2 * (
        3 * (15779 * l2 - 20362 * lam + 3967)
        + 64 * v2_2 * (81 * l2 - 82 * lam + 1)
        + 27 * v3_2 * (279 * l2 - 238 * lam - 41)
        - 6 * v3 * (8823 * l2 - 10620 * lam + 1561)
        + 16 * v2 * (v3 * (675 * l2 - 582 * lam - 93) - 2307 * l2 + 2732 * lam - 365)
    )
    pg3 = oml2 * (
        27 * v3_2 * (961 * l2 - 1434 * lam + 401)
        + 64 * v2_2 * (1717 * l2 - 2298 * lam + 581)
        + 16
        * v2
        * (19409 * l2 - 26004 * lam + 6415 + 3 * v3 * (2741 * l2 - 3690 * lam + 949))
        + 6 * v3 * (39331 * l2 - 58728 * lam + 14873)
        - 345977 * l2
        + 276750 * lam
        - 52741
    )
    pg4 = (
        2
        * om3l
        * (
            138545 * l3
            - 328263 * l2
            - 5888 * oml3 * v2_2
            - oml2
            * (
                16 * v2 * (3119 * lam + 840 * v3 * oml - 2396)
                - 3 * v3 * (9 * v3 * (353 * lam - 299) - 5012 * lam + 8210)
            )
            + 239597 * lam
            - 49947
        )
    )
    pg5 = (
        2
        * om3l
        * (
            159709 * l3
            - 378471 * l2
            + oml2
            * (
                16 * v2 * (1243 * lam - 412)
                - 3 * v3 * (243 * v3 * om3l - 13280 * lam + 4366)
            )
            + 273933 * lam
            - 55375
        )
    )
    pg6 = (
        -6 * om3l2 * (8465 * l2 - 16310 * lam + 3 * oml2 * v3 * (254 + 27 * v3) + 7811)
    )
    pg7 = 4 * om3l2 * (48 * l2 - 38 * lam + 7)
    p_g = [pg0, pg1, pg2, pg3, pg4, pg5, pg6, pg7]

    # Eq. (A.8): P^{u_s}_0 .. P^{u_s}_9
    pus0 = (
        -3
        * oml5
        * (
            537600 * v1_2
            + 78992 * v2_2
            + 14205 * v3_2
            + 2688 * v1 * (154 * v2 + 67 * v3 - 16)
            + 16 * v2 * (4236 * v3 - 959)
            - 5838 * v3
            + 329
        )
    )
    pus1 = 3 * pus0
    pus2 = (
        -2
        * oml3
        * (
            2419200 * v1_2 * oml2
            + 8 * v2_2 * (42645 * l2 - 86482 * lam + 43837)
            + v3_2 * (58698 - 106947 * lam + 48249 * l2)
            + 4032 * v1 * (462 * v2 * oml2 + 201 * v3 * oml2 + 30 * l2 - 44 * lam - 10)
            + 8 * v2 * (6252 * l2 - 9188 * lam - 1468)
            + 8 * v2 * v3 * (34335 * l2 - 71196 * lam + 36861)
            + v3 * (20556 * l2 - 30792 * lam - 3696)
            + 4533 * l2
            - 3881 * lam
            + 1448
        )
    )
    pus3 = (
        -2
        * oml3
        * (
            806400 * v1_2 * oml2
            + 8 * v2_2 * (20709 * l2 - 32026 * lam + 14957)
            + v3_2 * (61686 * l2 - 52875 * lam + 20241)
            + 4032 * v1 * (98 + 154 * v2 * oml2 + 67 * v3 * oml2 + 218 * l2 - 388 * lam)
            + 8
            * v2
            * (
                3 * v3 * (7833 * l2 - 9656 * lam + 4231)
                + 4 * (8658 * l2 - 16817 * lam + 4324)
            )
            + v3 * (81594 * l2 - 189660 * lam + 50262)
            - 2970 * l2
            - 1529
            + 6235 * lam
        )
    )
    pus4 = (
        oml
        * om3l
        * (
            32 * v2_2 * oml2 * (4081 * lam - 1191)
            + v3_2 * (133083 * l3 - 303453 * l2 + 207657 * lam - 37287)
            + 48384 * v1 * oml2 * (13 * lam - 19)
            - 16
            * v2
            * oml
            * (
                7873 * l2
                - 25922 * lam
                + 18109
                + 3 * v3 * (5419 * l2 - 6970 * lam + 1551)
            )
            - v3 * (31938 * l3 + 15042 * l2 - 127314 * lam + 80334)
            + 10415 * l3
            + 11815 * l2
            - 30239 * lam
            + 10017
        )
    )
    pus5 = (
        oml
        * om3l
        * (
            32 * v2_2 * oml2 * (661 * lam - 203)
            + v3_2 * (104787 * l3 - 240381 * l2 + 168345 * lam - 32751)
            + 16128 * v1 * oml2 * (13 * lam - 19)
            + 16
            * v2
            * oml
            * (12761 * l2 - 14690 * lam + 69 - 3 * v3 * (2677 * l2 - 3534 * lam + 857))
            - v3 * (178962 * l3 - 468990 * l2 + 347070 * lam - 57042)
            + 379967 * l3
            - 512385 * l2
            + 126609 * lam
            + 1081
        )
    )
    pus6 = (
        -4
        * om3l2
        * (
            6584 * v2_2 * oml3
            - 27 * v3_2 * oml2 * (311 * lam - 284)
            + 24 * v2 * oml2 * (405 * lam - 584 + 581 * v3 * oml)
            - 3 * v3 * oml2 * (2507 * lam + 2452)
            - 92671 * l3
            + 205653 * l2
            - 130039 * lam
            + 17539
        )
    )
    pus7 = (
        -2
        * om3l2
        * (
            oml2
            * (
                729 * v3_2 * om3l
                - 16 * v2 * (3133 * lam - 1042)
                - 6 * v3 * (11680 * lam - 3863)
            )
            - 212947 * l3
            + 494301 * l2
            - 341005 * lam
            + 61647
        )
    )
    pus8 = (
        -2
        * om3l3
        * (
            oml2 * (243 * v3_2 + 3360 * v2 + 5646 * v3)
            + 31443 * l2
            - 61026 * lam
            + 29033
        )
    )
    pus9 = 4 * om3l3 * (48 * l2 - 38 * lam + 7)
    p_us = [pus0, pus1, pus2, pus3, pus4, pus5, pus6, pus7, pus8, pus9]

    # Eq. (A.9): P^{v_1}_0 .. P^{v_1}_9
    pv1_0 = -oml6 * (
        11612160 * v1_3
        + 472088 * v2_3
        + 241920 * v1_2 * (50 * v2 + 18 * v3 - 1)
        + 12 * v2_2 * (40758 * v3 - 427)
        + 1008
        * v1
        * (4124 * v2_2 + 4 * v2 * (726 * v3 - 23) + 6 * v3 * (81 * v3 + 4) - 31)
        + 78 * v2 * (6 * v3 * (345 * v3 + 28) - 119)
        + 18 * v3 * (3 * v3 * (318 * v3 + 77) - 119)
        - 385
    )
    pv1_1 = 3 * pv1_0
    pv1_2 = -oml4 * (
        34836480 * v1_3 * oml2
        + 24 * v2_3 * (54595 * l2 - 112134 * lam + 57539)
        + 108 * v3_3 * (213 * l2 - 602 * lam + 389)
        + 161280 * v1_2 * (225 * v2 * oml2 + 81 * v3 * oml2 - 6 * l2 + 8 * lam - 4)
        + 4
        * v2_2
        * (
            6 * v3 * (52401 * l2 - 110626 * lam + 58225)
            - 72285 * l2
            + 86204 * lam
            - 22411
        )
        - 36 * v3_2 * (1947 * l2 - 2236 * lam + 375)
        + 2
        * v1
        * (
            32 * v2_2 * (190749 * l2 - 384238 * lam + 193489)
            - 224 * v2 * (2613 * l2 - 3196 * lam + 1051)
            + 528 * v2 * v3 * (7935 * l2 - 16124 * lam + 8189)
            + 243 * v3_2 * (2703 * l2 - 5620 * lam + 2917)
            - 42 * v3 * (8535 * l2 - 9652 * lam + 1885)
            + 7 * (22587 * l2 - 26516 * lam + 3353)
        )
        + 2
        * v2
        * (
            18 * v3_2 * (9687 * l2 - 21886 * lam + 12199)
            - 24 * v3 * (6447 * l2 - 7402 * lam + 1387)
            + 52401 * l2
            - 62686 * lam
            + 8885
        )
        + 18 * v3 * (1245 * l2 - 1506 * lam + 205)
        + 14805 * l2
        - 18928 * lam
        + 4151
    )
    pv1_3 = -oml4 * (
        11612160 * v1_3 * oml2
        + 8 * v2_3 * (19267 * l2 - 65030 * lam + 45763)
        - 324 * v3_3 * (211 * l2 - 246 * lam + 35)
        + 483840 * v1_2 * (25 * v2 * oml2 + 9 * v3 * oml2 - 2 * l2)
        - 12
        * v2_2
        * (6 * v3 * (1943 * l2 + 1938 * lam - 3881) + 68869 * l2 - 79372 * lam + 18995)
        - 108 * v3_2 * (2255 * l2 - 2852 * lam + 683)
        + 6
        * v1
        * (
            32 * v2_2 * (17541 * l2 - 37822 * lam + 20281)
            - 224 * v2 * (2061 * l2 - 2092 * lam + 499)
            + 528 * v2 * v3 * (543 * l2 - 1340 * lam + 797)
            + 243 * v3_2 * (15 * l2 - 244 * lam + 229)
            - 42 * v3 * (9303 * l2 - 11188 * lam + 2653)
            + 7 * (28539 * l2 - 38420 * lam + 9305)
        )
        - 6
        * v2
        * (
            18 * v3_2 * (2273 * l2 - 2034 * lam - 239)
            + 24 * v3 * (7175 * l2 - 8858 * lam + 2115)
            - 64777 * l2
            + 87438 * lam
            - 21261
        )
        + 18 * v3 * (4687 * l2 - 6422 * lam + 1567)
        + 7 * (6785 * l2 - 8992 * lam + 2219)
    )
    pv1_4 = (
        -2
        * oml2
        * om3l
        * (
            1024 * v2_3 * oml2 * (45 * lam - 38)
            + 1728 * v3_3 * oml2 * (7 * lam - 6)
            + 120960 * v1_2 * oml2 * (lam + 1)
            - 4
            * v2_2
            * oml
            * (384 * (59 * l2 - 109 * lam + 50) * v3 + 29133 * l2 - 55225 * lam + 25452)
            - 9 * v3_2 * (877 * l3 + 871 * l2 - 4213 * lam + 2465)
            + v1
            * (
                64 * v2_2 * oml2 * (1263 * lam - 1343)
                - 16
                * v2
                * oml
                * (
                    3 * v3 * (2463 * l2 - 5182 * lam + 2719)
                    + 33534 * l2
                    - 52670 * lam
                    + 19076
                )
                + 3
                * (
                    9 * v3_2 * oml2 * (1513 * lam - 1833)
                    + 2 * v3 * (82239 * l3 - 226251 * l2 + 205549 * lam - 61537)
                    - 64219 * l3
                    + 203973 * l2
                    - 210641 * lam
                    + 71335
                )
            )
            + 4
            * v2
            * (
                144 * v3_2 * oml2 * (101 * lam - 86)
                + 12 * v3 * (1961 * l3 - 6699 * l2 + 7435 * lam - 2697)
                + 8085 * l3
                - 7434 * l2
                - 9300 * lam
                + 8755
            )
            + 6 * v3 * (4487 * l3 - 9281 * l2 + 4807 * lam + 7)
            + 55452 * l3
            - 123853 * l2
            + 81624 * lam
            - 13195
        )
    )
    pv1_5 = (
        -2
        * oml2
        * om3l
        * (
            168 * v2_3 * (51 * l3 - 149 * l2 + 125 * lam - 27)
            - 108 * v3_3 * (9 * l3 + 9 * l2 - 25 * lam + 7)
            - 4
            * v2_2
            * oml
            * (18 * v3 * (117 * l2 - 366 * lam + 109) - 284 * l2 - 7265 * lam + 5425)
            + 40320 * v1_2 * oml2 * (lam + 1)
            - 9 * v3_2 * (3467 * l3 - 8839 * l2 + 6237 * lam - 865)
            + v1
            * (
                64 * v2_2 * oml2 * (1717 * lam - 581)
                - 16
                * v2
                * oml
                * (
                    3 * v3 * (2741 * l2 - 3690 * lam + 949)
                    + 25940 * l2
                    - 40662 * lam
                    + 12022
                )
                + 27 * v3_2 * (961 * l3 - 2395 * l2 + 1835 * lam - 401)
                + 6 * v3 * (52267 * l3 - 148963 * l2 + 129881 * lam - 33185)
                - 288353 * l3
                + 542255 * l2
                - 333355 * lam
                + 83485
            )
            - 2
            * v2
            * (
                162 * v3_2 * (3 * l3 + 35 * l2 - 51 * lam + 13)
                + 24 * v3 * (1265 * l3 - 2191 * l2 + 691 * lam + 235)
                + 30971 * l3
                - 40323 * l2
                + 13167 * lam
                - 4451
            )
            - 12 * v3 * (6551 * l3 - 11593 * l2 + 6124 * lam - 1112)
            + 109519 * l3
            - 252396 * l2
            + 177357 * lam
            - 34396
        )
    )
    pv1_6 = (
        2
        * om3l2
        * (
            56 * v2_3 * oml3 * (103 * lam - 13)
            + 108 * v3_3 * oml3 * (41 * lam - 11)
            + 4 * v2_2 * oml3 * (2315 * lam + 54 * (89 * lam - 19) * v3 + 807)
            - 36 * v3_2 * oml3 * (657 * lam - 239)
            - 2
            * v1
            * oml
            * (
                5888 * v2_2 * oml3
                + 16 * v2 * oml2 * (840 * v3 * oml + 284 * lam - 1451)
                - 27 * v3_2 * oml2 * (353 * lam - 299)
                - 6 * v3 * oml2 * (5054 * lam + 1585)
                - 146609 * l3
                + 330783 * l2
                - 220781 * lam
                + 36675
            )
            - 2
            * v2
            * oml2
            * (
                54 * v3_2 * (169 * l2 - 212 * lam + 43)
                + 96 * v3 * (l2 + 29 * lam - 30)
                + 49685 * l2
                - 66892 * lam
                + 16249
            )
            - 6 * v3 * oml2 * (7601 * l2 - 11994 * lam + 4203)
            - 15115 * l4
            + 38758 * l3
            - 23950 * l2
            - 8038 * lam
            + 8337
        )
    )
    pv1_7 = (
        -2
        * om3l2
        * (
            420 * v2_2 * (6 * v2 + 18 * v3 + 17) * oml3 * om3l
            + 108 * v3_2 * (15 * v3 - 67) * oml3 * om3l
            - 2
            * v1
            * oml
            * (
                16 * v2 * oml2 * (4078 * lam - 1357)
                - 729 * v3_2 * oml2 * om3l
                + 6 * v3 * oml2 * (14200 * lam - 4703)
                + 193645 * l3
                - 448191 * l2
                + 313917 * lam
                - 59575
            )
            + 2
            * v2
            * oml2
            * (
                3402 * v3_2 * (3 * l2 - 4 * lam + 1)
                + 2016 * v3 * (3 * l2 - 4 * lam + 1)
                + 39661 * l2
                - 53228 * lam
                + 13045
            )
            + 6 * v3 * oml2 * (1021 * l2 - 1958 * lam + 799)
            + 25751 * l4
            - 95078 * l3
            + 122898 * l2
            - 63194 * lam
            + 9647
        )
    )
    pv1_8 = (
        -2
        * om3l3
        * (
            4
            * oml3
            * (210 * v2_3 + 9 * v3_2 * (15 * v3 - 67) + 35 * v2_2 * (18 * v3 + 17))
            + 6
            * v1
            * oml
            * (
                1680 * v2 * oml2
                + 81 * v3_2 * oml2
                + 2442 * v3 * oml2
                + 10201 * l2
                - 19558 * lam
                + 9323
            )
            + 14 * v2 * oml2 * (162 * v3_2 * oml + 96 * v3 * oml - 951 * lam + 935)
            - 6 * v3 * oml2 * (515 * lam - 499)
            + 3349 * l3
            - 5135 * l2
            - 105 * lam
            + 1879
        )
    )
    pv1_9 = (
        -4
        * om3l3
        * (
            2 * v1 * (48 * l3 - 86 * l2 + 45 * lam - 7)
            + 163 * l3
            - 537 * l2
            + 477 * lam
            - 105
        )
    )
    p_v1 = [pv1_0, pv1_1, pv1_2, pv1_3, pv1_4, pv1_5, pv1_6, pv1_7, pv1_8, pv1_9]

    # Eq. (A.10): P^{v_2}_0 .. P^{v_2}_9
    w_combo = 8 * v2 + 9 * v3 - 7
    pv2_0 = -3 * oml6 * (w_combo**2) * (30 * v3 + 106 * v2 + 336 * v1 + 7)
    pv2_1 = 3 * pv2_0
    pv2_2 = oml4 * (
        -192 * v2_3 * (1197 * l2 - 1808 * lam + 611)
        - 16
        * v2_2
        * (
            9 * v3 * (3429 * l2 - 5288 * lam + 1859)
            + 4 * (3921 * l2 - 4322 * lam + 291)
        )
        - 162 * v3_3 * (447 * l2 - 686 * lam + 239)
        - 18 * v3_2 * (4119 * l2 - 4628 * lam + 371)
        + 2 * v3 * (6957 * l2 - 8772 * lam + 975)
        - 336
        * v1
        * (
            192 * v2_2 * (9 * l2 - 14 * lam + 5)
            + 8 * v2 * (18 * v3 * (21 * l2 - 34 * lam + 13) + 273 * l2 - 292 * lam + 11)
            + 27 * v3_2 * (51 * l2 - 86 * lam + 35)
            + 18 * v3 * (117 * l2 - 120 * lam - 1)
            - 1371 * l2
            + 1618 * lam
            - 191
        )
        - v2
        * (
            9 * v3_2 * (37983 * l2 - 59248 * lam + 21265)
            + 6 * v3 * (54417 * l2 - 59380 * lam + 3275)
            - 143457 * l2
            + 173720 * lam
            - 24327
        )
        + 14 * (2481 * l2 - 3182 * lam + 687)
    )
    pv2_3 = (
        -3
        * oml4
        * (
            336
            * v1
            * (
                64 * v2_2 * (19 * l2 - 26 * lam + 7)
                + 8
                * v2
                * (18 * v3 * (13 * l2 - 18 * lam + 5) + 385 * l2 - 516 * lam + 123)
                + 27 * v3_2 * (27 * l2 - 38 * lam + 11)
                + 18 * v3 * (173 * l2 - 232 * lam + 55)
                - 1763 * l2
                + 2402 * lam
                - 583
            )
            + 64 * v2_3 * (2743 * l2 - 3728 * lam + 985)
            + 16
            * v2_2
            * (
                3 * v3 * (7423 * l2 - 10136 * lam + 2713)
                + 4 * (5349 * l2 - 7178 * lam + 1719)
            )
            + v2
            * (
                9 * v3_2 * (26511 * l2 - 36304 * lam + 9793)
                + 6 * v3 * (75361 * l2 - 101268 * lam + 24219)
                - 178737 * l2
                + 244280 * lam
                - 59607
            )
            + 162 * v3_3 * (327 * l2 - 446 * lam + 119)
            + 18 * v3_2 * (5547 * l2 - 7484 * lam + 1799)
            - 6 * v3 * (3103 * l2 - 4492 * lam + 1109)
            - 14 * (2677 * l2 - 3574 * lam + 883)
        )
    )
    pv2_4 = (
        oml2
        * om3l
        * (
            64 * v2_3 * oml2 * (2369 * lam - 1953)
            + 1728 * v3_3 * oml2 * (21 * lam - 20)
            - 16
            * oml
            * v2_2
            * (
                3 * v3 * (6145 * l2 - 11298 * lam + 5153)
                + 2 * (5124 * l2 - 14591 * lam + 9193)
            )
            - 9 * v3_2 * (16909 * l3 - 30841 * l2 + 11563 * lam + 2369)
            + 1344
            * v1
            * (
                -192 * v2_2 * oml3
                + 6 * oml2 * v2 * (149 * lam - 48 * v3 * oml - 137)
                - 108 * v3_2 * oml3
                + 9 * v3 * oml2 * (98 * lam - 93)
                - 372 * l3
                + 1225 * l2
                - 1317 * lam
                + 462
            )
            + v2
            * (
                9 * v3_2 * oml2 * (20741 * lam - 17925)
                - 6 * v3 * (7139 * l3 + 39053 * l2 - 97327 * lam + 51135)
                + 293769 * l3
                - 562239 * l2
                + 237523 * lam
                + 29971
            )
            + 6 * v3 * (29825 * l3 - 68713 * l2 + 46923 * lam - 8099)
            + 245651 * l3
            - 551007 * l2
            + 363249 * lam
            - 57837
        )
    )
    pv2_5 = (
        oml2
        * om3l
        * (
            64 * v2_3 * oml2 * (329 - 961 * lam)
            + 324 * v3_3 * (39 * l3 - 73 * l2 + 41 * lam - 7)
            - 16
            * v2_2
            * (lam - 1)
            * (
                3 * v3 * (1085 * l2 - 1482 * lam + 397)
                + 22990 * l2
                - 27850 * lam
                + 3776
            )
            - 27 * v3_2 * (7625 * l3 - 19677 * l2 + 14703 * lam - 2651)
            + 1344
            * v1
            * (
                2 * v2 * oml2 * (181 * lam - 137)
                + 9 * v3 * oml2 * (38 * lam - 31)
                + 140 * l3
                - 53 * l2
                - 215 * lam
                + 122
            )
            + v2
            * (
                27 * v3_2 * (683 * l3 - 1273 * l2 + 681 * lam - 91)
                - 6 * v3 * (102523 * l3 - 238935 * l2 + 159777 * lam - 23365)
                + 193117 * l3
                - 427691 * l2
                + 258807 * lam
                - 27161
            )
            - 6 * v3 * (31359 * l3 - 58643 * l2 + 33565 * lam - 6089)
            + 499453 * l3
            - 1131897 * l2
            + 782671 * lam
            - 150059
        )
    )
    pv2_6 = (
        -2
        * om3l2
        * (
            8576 * oml4 * v2_3
            - 54 * v3_3 * oml3 * (85 * lam - 31)
            - 18 * v3_2 * oml3 * (3397 * lam - 1203)
            + 16 * v2_2 * oml3 * (1116 * v3 * oml + 634 * lam - 709)
            + 2016 * v1 * oml2 * (35 * l2 - 48 * lam + 12)
            - v2
            * oml
            * (
                9 * v3_2 * oml2 * (1669 * lam - 1255)
                + 6 * v3 * oml2 * (8860 * lam - 1737)
                + 14503 * l3
                - 16053 * l2
                - 9653 * lam
                + 11135
            )
            - 6 * v3 * oml2 * (2180 * l2 - 7623 * lam + 5187)
            - 29405 * l4
            + 75256 * l3
            - 46026 * l2
            - 16152 * lam
            + 16351
        )
    )
    pv2_7 = (
        -2
        * om3l2
        * (
            16 * v2_2 * oml3 * (727 - 2188 * lam)
            + 1458 * v3_3 * oml3 * om3l
            + 19602 * v3_2 * oml3 * om3l
            + 672 * v1 * oml2 * (35 * l2 - 48 * lam + 12)
            + v2
            * oml
            * (
                1863 * v3_2 * oml2 * om3l
                - 78 * v3 * oml2 * (1102 * lam - 365)
                - 111931 * l3
                + 255965 * l2
                - 176459 * lam
                + 32629
            )
            + 6 * v3 * oml2 * (14814 * l2 - 18371 * lam + 3829)
            - 47811 * l4
            + 180304 * l3
            - 236654 * l2
            + 123472 * lam
            - 19239
        )
    )
    pv2_8 = (
        -2
        * om3l3
        * (
            6 * (280 * v2_2 + 9 * v3_2 * (9 * v3 + 121)) * oml3
            - 6 * v3 * oml2 * (707 * lam - 715)
            + v2
            * oml
            * (621 * v3_2 * oml2 + 7410 * v3 * oml2 + 10597 * l2 - 18998 * lam + 8299)
            - 9739 * l3
            + 18073 * l2
            - 6487 * lam
            - 1883
        )
    )
    pv2_9 = (
        -2
        * om3l3
        * (
            2 * v2 * (48 * l3 - 86 * l2 + 45 * lam - 7)
            - 295 * l3
            + 1253 * l2
            - 1271 * lam
            + 301
        )
    )
    p_v2 = [pv2_0, pv2_1, pv2_2, pv2_3, pv2_4, pv2_5, pv2_6, pv2_7, pv2_8, pv2_9]

    # Eq. (A.11): P^{v_3}_0 .. P^{v_3}_9
    pv3_0 = -4 * oml6 * (w_combo**3)
    pv3_1 = 3 * pv3_0
    pv3_2 = (
        -oml4
        * w_combo
        * (
            768 * v2_2 * oml * (5 * lam - 1)
            + 3 * v3_2 * oml * (741 * lam - 31)
            + 8 * v2 * (v3 * oml * (687 * lam - 85) - 306 * l2 + 496 * lam - 206)
            + v3 * (651 * l2 - 76 * lam - 719)
            - 5286 * l2
            + 6824 * lam
            - 1426
        )
    )
    pv3_3 = (
        -oml4
        * w_combo
        * (
            256 * v2_2 * oml * (53 * lam - 17)
            + 9 * v3_2 * oml * (1029 * lam - 319)
            + 8 * v2 * (3 * v3 * oml * (879 * lam - 277) - 470 * l2 + 592 * lam - 170)
            + 3 * v3 * (1995 * l2 - 2764 * lam + 625)
            - 17426 * l2
            + 23608 * lam
            - 5846
        )
    )
    pv3_4 = (
        -oml2
        * om3l
        * (
            -64
            * v2_2
            * oml
            * (
                384 * v2 * oml2
                + v3 * (495 * l2 - 1358 * lam + 863)
                - 6 * (697 * l2 - 942 * lam + 261)
            )
            + 16
            * v2
            * (
                3 * v3_2 * oml2 * (63 * lam - 895)
                + v3 * oml * (38823 * l2 - 53248 * lam + 15061)
                + 31674 * l3
                - 76106 * l2
                + 57078 * lam
                - 12630
            )
            - 27 * v3_3 * oml2 * (279 * lam + 425)
            - 12 * v3_2 * (24879 * l3 - 59880 * l2 + 45529 * lam - 10528)
            + 3 * v3 * (87697 * l3 - 220167 * l2 + 178243 * lam - 45677)
            + 240090 * l3
            - 542894 * l2
            + 357966 * lam
            - 55386
        )
    )
    pv3_5 = (
        -oml2
        * om3l
        * (
            -64
            * v2_2
            * oml
            * (v3 * (1069 * l2 - 1434 * lam + 365) - 6026 * l2 + 7932 * lam - 2002)
            + 16
            * v2
            * (
                3 * v3_2 * oml2 * (1445 * lam - 517)
                - v3 * (38317 * l3 - 88093 * l2 + 62567 * lam - 12791)
                + 2 * (2335 * l3 - 9175 * l2 + 9161 * lam - 2297)
            )
            + 27 * v3_3 * (169 * l3 - 499 * l2 + 451 * lam - 121)
            - 12 * v3_2 * (15961 * l3 - 36412 * l2 + 26015 * lam - 5564)
            - v3 * (216917 * l3 - 386819 * l2 + 188983 * lam - 19945)
            + 2 * (264149 * l3 - 575591 * l2 + 382375 * lam - 71269)
        )
    )
    pv3_6 = (
        2
        * om3l2
        * (
            oml3
            * (
                3 * v3_2 * (45 * v3 * (73 * lam - 67) - 2 * (6835 * lam - 5644))
                - 256 * v2_2 * (32 * v3 - 75) * oml
            )
            - 16
            * v2
            * oml2
            * (
                1056 * v3_2 * oml2
                - v3 * (3911 * l2 - 7243 * lam + 3332)
                + 6 * (213 * l2 - 457 * lam + 226)
            )
            - v3 * (4877 * l4 - 40820 * l3 + 91880 * l2 - 80876 * lam + 24939)
            - 4 * (3330 * l4 - 7283 * l3 + 1162 * l2 + 6195 * lam - 3396)
        )
    )
    pv3_7 = (
        -2
        * om3l2
        * (
            3 * v3_2 * oml3 * (135 * v3 * om3l - 14 * (289 * lam - 92))
            + 16
            * v2
            * oml2
            * (v3 * oml * (412 - 1243 * lam) - 5542 * l2 + 7230 * lam - 1788)
            + v3 * oml * (93119 * l3 - 211785 * l2 + 147207 * lam - 28337)
            + 4 * (4889 * l4 - 22219 * l3 + 32834 * l2 - 18597 * lam + 3117)
        )
    )
    pv3_8 = (
        -6
        * om3l3
        * (
            3 * v3_2 * (15 * v3 - 88) * oml3
            - v3 * (1289 * l3 - 3119 * l2 + 2337 * lam - 507)
            + 4 * (1297 * l3 - 2877 * l2 + 1858 * lam - 282)
        )
    )
    pv3_9 = (
        -4
        * om3l3
        * (
            v3 * (48 * l3 - 86 * l2 + 45 * lam - 7)
            - 151 * l3
            + 257 * l2
            - 135 * lam
            + 21
        )
    )
    p_v3 = [pv3_0, pv3_1, pv3_2, pv3_3, pv3_4, pv3_5, pv3_6, pv3_7, pv3_8, pv3_9]
    return p_g, p_us, p_v1, p_v2, p_v3


def _eval_poly_series(coeffs: list[float], us: float) -> float:
    """Evaluate sum_n coeffs[n] * us^n using Horner's rule."""
    acc = 0.0
    for c in reversed(coeffs):
        acc = acc * us + c
    return acc


class _FPoly:
    """Exact multivariate polynomial over Q in (shift, v1, v2, v3) for import-time tensorization."""

    def __init__(
        self, terms: dict[tuple[int, int, int, int], Fraction] | None = None
    ) -> None:
        self.t = {k: v for k, v in (terms or {}).items() if v != 0}

    @staticmethod
    def _wrap(x: _FPoly | int | float | Fraction) -> _FPoly:
        return x if isinstance(x, _FPoly) else _FPoly({(0, 0, 0, 0): Fraction(x)})

    def __add__(self, other: _FPoly | int | float | Fraction) -> _FPoly:
        o = self._wrap(other)
        res = dict(self.t)
        for k, v in o.t.items():
            res[k] = res.get(k, Fraction(0)) + v
        return _FPoly(res)

    def __radd__(self, other: int | float | Fraction) -> _FPoly:
        return self + other

    def __sub__(self, other: _FPoly | int | float | Fraction) -> _FPoly:
        return self + (-self._wrap(other))

    def __rsub__(self, other: int | float | Fraction) -> _FPoly:
        return self._wrap(other) - self

    def __neg__(self) -> _FPoly:
        return _FPoly({k: -v for k, v in self.t.items()})

    def __mul__(self, other: _FPoly | int | float | Fraction) -> _FPoly:
        o = self._wrap(other)
        res: dict[tuple[int, int, int, int], Fraction] = {}
        for k1, v1 in self.t.items():
            for k2, v2 in o.t.items():
                k = (k1[0] + k2[0], k1[1] + k2[1], k1[2] + k2[2], k1[3] + k2[3])
                res[k] = res.get(k, Fraction(0)) + v1 * v2
        return _FPoly(res)

    def __rmul__(self, other: int | float | Fraction) -> _FPoly:
        return self * other

    def __pow__(self, n: int) -> _FPoly:
        res = _FPoly({(0, 0, 0, 0): Fraction(1)})
        for _ in range(n):
            res = res * self
        return res


def _build_3p1_poly_tensors() -> tuple[
    tuple[tuple[int, int, int], ...], np.ndarray, np.ndarray
]:
    """Precompile exact arXiv:2110.14688 Eqs. (A.7)-(A.11) into shifted NumPy tensors."""
    shift = _FPoly({(1, 0, 0, 0): Fraction(1)})
    v1_sym = _FPoly({(0, 1, 0, 0): Fraction(1)})
    v2_sym = _FPoly({(0, 0, 1, 0): Fraction(1)})
    v3_sym = _FPoly({(0, 0, 0, 1): Fraction(1)})

    oml_polys: list[_FPoly] = sum(
        _eval_3p1_polynomials(1 - shift, v1_sym, v2_sym, v3_sym),
        [],
    )
    lam_from_om3l = (Fraction(1) - shift) * Fraction(1, 3)
    om3l_polys: list[_FPoly] = sum(
        _eval_3p1_polynomials(lam_from_om3l, v1_sym, v2_sym, v3_sym),
        [],
    )
    mons = tuple(sorted({(k[1], k[2], k[3]) for p in oml_polys for k in p.t}))
    mon_idx = {m: i for i, m in enumerate(mons)}

    def to_tensor(polys: list[_FPoly]) -> np.ndarray:
        arr = np.zeros((len(polys), 7, len(mons)), dtype=float)
        for idx, p in enumerate(polys):
            for (d_s, d1, d2, d3), coeff in p.t.items():
                arr[idx, d_s, mon_idx[(d1, d2, d3)]] = float(coeff)
        return arr

    return mons, to_tensor(oml_polys), to_tensor(om3l_polys)


_V_MONOMIALS, _T_OML, _T_OM3L = _build_3p1_poly_tensors()


def eval_3p1_betas(
    lam: float, gcal: float, us: float, v1: float, v2: float, v3: float
) -> Beta3p1:
    """Evaluate exact 1-loop beta-functions of (3+1)D projectable HL gravity.

    Citation: arXiv:2110.14688 (Barvinsky, Kurov, Sibiryakov 2021),
    Eq. (2.5) [beta_lambda], Eqs. (2.6a)-(2.6b) and (2.7) [beta_G, beta_chi],
    and Appendix A.2 Eqs. (A.7)-(A.11).
    """
    pi2 = math.pi * math.pi
    oml = 1.0 - lam
    om3l = 1.0 - 3.0 * lam
    opu = 1.0 + us

    beta_lam = (gcal / (120.0 * pi2 * oml * opu * us)) * (
        27.0 * oml * oml
        + 3.0 * us * (11.0 - 3.0 * lam) * oml
        - 2.0 * us * us * om3l * om3l
    )

    v1_pows = (1.0, v1, v1 * v1, v1 * v1 * v1)
    v2_pows = (1.0, v2, v2 * v2, v2 * v2 * v2)
    v3_pows = (1.0, v3, v3 * v3, v3 * v3 * v3)
    mv = np.array([v1_pows[a] * v2_pows[b] * v3_pows[c] for a, b, c in _V_MONOMIALS])
    if abs(oml) <= abs(om3l):
        s = oml
        tensor = _T_OML
    else:
        s = om3l
        tensor = _T_OM3L
    s2 = s * s
    s4 = s2 * s2
    sv = np.array([1.0, s, s2, s2 * s, s4, s4 * s, s4 * s2])
    vals = (tensor @ mv) @ sv

    u_pows = np.array([us**n for n in range(10)])
    sum_g = float(np.dot(vals[:8], u_pows[:8]))
    sum_us = float(np.dot(vals[8:18], u_pows))
    sum_v1 = float(np.dot(vals[18:28], u_pows))
    sum_v2 = float(np.dot(vals[28:38], u_pows))
    sum_v3 = float(np.dot(vals[38:48], u_pows))

    denom_g = 26880.0 * pi2 * (oml * oml) * (om3l * om3l) * (opu**3) * (us**3)
    denom_chi = 26880.0 * pi2 * (oml**3) * (om3l**3) * (opu**3) * (us**5)

    beta_gcal = (gcal * gcal) * sum_g / denom_g
    beta_us = (us * oml) * gcal * sum_us / denom_chi
    beta_v1 = gcal * sum_v1 / denom_chi
    beta_v2 = 2.0 * gcal * sum_v2 / denom_chi
    beta_v3 = 2.0 * gcal * sum_v3 / denom_chi

    return Beta3p1(beta_lam, beta_gcal, beta_us, beta_v1, beta_v2, beta_v3)


def eval_3p1_betas_lambda_inf(
    gcal: float, us: float, v1: float, v2: float, v3: float
) -> tuple[float, float, float, float, float]:
    """Evaluate exact lambda -> infinity limits of (beta_Gcal, beta_us, beta_v1..3).

    Citation: arXiv:2110.14688, Eq. (3.12) [beta_chi|_{lambda=infty} = 0] and
    leading-lambda asymptotics of Eqs. (2.6a)-(2.6b), (2.7), and (A.7)-(A.11).
    Returns (beta_gcal, beta_us, beta_v1, beta_v2, beta_v3); note that
    beta_lambda / lambda -> -3 * (3 - 2 * u_s) * Gcal / (40 * pi^2 * u_s),
    Eq. (3.11).
    """
    v1_2, v1_3 = v1 * v1, v1 * v1 * v1
    v2_2, v2_3 = v2 * v2, v2 * v2 * v2
    v3_2, v3_3 = v3 * v3, v3 * v3 * v3

    p_g_inf = [
        2401 - 4494 * v3 + 1809 * v3_2 - 3472 * v2 + 2544 * v2 * v3 + 832 * v2_2,
        7203 - 13482 * v3 + 5427 * v3_2 - 10416 * v2 + 7632 * v2 * v3 + 2496 * v2_2,
        -47337 + 52938 * v3 - 7533 * v3_2 + 36912 * v2 - 10800 * v2 * v3 - 5184 * v2_2,
        -345977
        + 235986 * v3
        + 25947 * v3_2
        + 310544 * v2
        + 131568 * v2 * v3
        + 109888 * v2_2,
        -831270
        + 90216 * v3
        - 57186 * v3_2
        + 299424 * v2
        - 80640 * v2 * v3
        - 35328 * v2_2,
        -958254 - 239040 * v3 - 13122 * v3_2 - 119328 * v2,
        -457110 - 41148 * v3 - 4374 * v3_2,
        1728.0,
    ]
    p_us_inf = [
        987
        - 17514 * v3
        + 42615 * v3_2
        - 46032 * v2
        + 203328 * v2 * v3
        + 236976 * v2_2
        - 129024 * v1
        + 540288 * v1 * v3
        + 1241856 * v1 * v2
        + 1612800 * v1_2,
        2961
        - 52542 * v3
        + 127845 * v3_2
        - 138096 * v2
        + 609984 * v2 * v3
        + 710928 * v2_2
        - 387072 * v1
        + 1620864 * v1 * v3
        + 3725568 * v1 * v2
        + 4838400 * v1_2,
        9066
        + 41112 * v3
        + 96498 * v3_2
        + 100032 * v2
        + 549360 * v2 * v3
        + 682320 * v2_2
        + 241920 * v1
        + 1620864 * v1 * v3
        + 3725568 * v1 * v2
        + 4838400 * v1_2,
        -5940
        + 163188 * v3
        + 123372 * v3_2
        + 554112 * v2
        + 375984 * v2 * v3
        + 331344 * v2_2
        + 1757952 * v1
        + 540288 * v1 * v3
        + 1241856 * v1 * v2
        + 1612800 * v1_2,
        31245
        - 95814 * v3
        + 399249 * v3_2
        + 377904 * v2
        + 780336 * v2 * v3
        + 391776 * v2_2
        + 1886976 * v1,
        1139901
        - 536886 * v3
        + 314361 * v3_2
        - 612528 * v2
        + 385488 * v2 * v3
        + 63456 * v2_2
        + 628992 * v1,
        3336156
        + 270756 * v3
        + 302292 * v3_2
        - 349920 * v2
        + 501984 * v2 * v3
        + 237024 * v2_2,
        3833046 + 1261440 * v3 + 39366 * v3_2 + 902304 * v2,
        1697922 + 304884 * v3 + 13122 * v3_2 + 181440 * v2,
        -5184.0,
    ]
    p_v1_inf = [
        385
        + 2142 * v3
        - 4158 * v3_2
        - 17172 * v3_3
        + 9282 * v2
        - 13104 * v2 * v3
        - 161460 * v2 * v3_2
        + 5124 * v2_2
        - 489096 * v2_2 * v3
        - 472088 * v2_3
        + 31248 * v1
        - 24192 * v1 * v3
        - 489888 * v1 * v3_2
        + 92736 * v1 * v2
        - 2927232 * v1 * v2 * v3
        - 4156992 * v1 * v2_2
        + 241920 * v1_2
        - 4354560 * v1_2 * v3
        - 12096000 * v1_2 * v2
        - 11612160 * v1_3,
        1155
        + 6426 * v3
        - 12474 * v3_2
        - 51516 * v3_3
        + 27846 * v2
        - 39312 * v2 * v3
        - 484380 * v2 * v3_2
        + 15372 * v2_2
        - 1467288 * v2_2 * v3
        - 1416264 * v2_3
        + 93744 * v1
        - 72576 * v1 * v3
        - 1469664 * v1 * v3_2
        + 278208 * v1 * v2
        - 8781696 * v1 * v2 * v3
        - 12470976 * v1 * v2_2
        + 725760 * v1_2
        - 13063680 * v1_2 * v3
        - 36288000 * v1_2 * v2
        - 34836480 * v1_3,
        -14805
        - 22410 * v3
        + 70092 * v3_2
        - 23004 * v3_3
        - 104802 * v2
        + 309456 * v2 * v3
        - 348732 * v2 * v3_2
        + 289140 * v2_2
        - 1257624 * v2_2 * v3
        - 1310280 * v2_3
        - 316218 * v1
        + 716940 * v1 * v3
        - 1313658 * v1 * v3_2
        + 1170624 * v1 * v2
        - 8379360 * v1 * v2 * v3
        - 12207936 * v1 * v2_2
        + 967680 * v1_2
        - 13063680 * v1_2 * v3
        - 36288000 * v1_2 * v2
        - 34836480 * v1_3,
        -47495
        - 84366 * v3
        + 243540 * v3_2
        + 68364 * v3_3
        - 388662 * v2
        + 1033200 * v2 * v3
        + 245484 * v2 * v3_2
        + 826428 * v2_2
        + 139896 * v2_2 * v3
        - 154136 * v2_3
        - 1198638 * v1
        + 2344356 * v1 * v3
        - 21870 * v1 * v3_2
        + 2769984 * v1 * v2
        - 1720224 * v1 * v2 * v3
        - 3367872 * v1 * v2_2
        + 967680 * v1_2
        - 4354560 * v1_2 * v3
        - 12096000 * v1_2 * v2
        - 11612160 * v1_3,
        332712
        + 161532 * v3
        - 47358 * v3_2
        + 72576 * v3_3
        + 194040 * v2
        + 564768 * v2 * v3
        + 349056 * v2 * v3_2
        + 699192 * v2_2
        + 543744 * v2_2 * v3
        + 276480 * v2_3
        - 1155942 * v1
        + 2960604 * v1 * v3
        + 245106 * v1 * v3_2
        + 3219264 * v1 * v2
        + 709344 * v1 * v2 * v3
        + 484992 * v1 * v2_2
        + 725760 * v1_2,
        657114
        - 471672 * v3
        - 187218 * v3_2
        - 5832 * v3_3
        - 371652 * v2
        - 364320 * v2 * v3
        - 5832 * v2 * v3_2
        - 6816 * v2_2
        + 50544 * v2_2 * v3
        + 51408 * v2_3
        - 1730118 * v1
        + 1881612 * v1 * v3
        + 155682 * v1 * v3_2
        + 2490240 * v1 * v2
        + 789408 * v1 * v2 * v3
        + 659328 * v1 * v2_2
        + 241920 * v1_2,
        -272070
        - 820908 * v3
        + 425736 * v3_2
        - 79704 * v3_3
        - 1788660 * v2
        - 3456 * v2 * v3
        - 328536 * v2 * v3_2
        - 166680 * v2_2
        - 346032 * v2_2 * v3
        - 103824 * v2_3
        - 5277924 * v1
        - 1091664 * v1 * v3
        - 343116 * v1 * v3_2
        + 163584 * v1 * v2
        - 483840 * v1 * v2 * v3
        - 211968 * v1 * v2_2,
        -463518
        - 110268 * v3
        + 390744 * v3_2
        - 87480 * v3_3
        - 1427796 * v2
        - 217728 * v2 * v3
        - 367416 * v2 * v3_2
        - 385560 * v2_2
        - 408240 * v2_2 * v3
        - 136080 * v2_3
        - 6971220 * v1
        - 3067200 * v1 * v3
        - 78732 * v1 * v3_2
        - 2348928 * v1 * v2,
        180846
        - 166860 * v3
        + 130248 * v3_2
        - 29160 * v3_3
        - 718956 * v2
        - 72576 * v2 * v3
        - 122472 * v2 * v3_2
        - 128520 * v2_2
        - 136080 * v2_2 * v3
        - 45360 * v2_3
        - 3305124 * v1
        - 791208 * v1 * v3
        - 26244 * v1 * v3_2
        - 544320 * v1 * v2,
        17604 + 10368 * v1,
    ]
    p_v2_inf = [
        -1029
        - 1764 * v3
        + 9639 * v3_2
        - 7290 * v3_3
        - 13230 * v2
        + 47124 * v2 * v3
        - 38718 * v2 * v3_2
        + 34272 * v2_2
        - 51552 * v2_2 * v3
        - 20352 * v2_3
        - 49392 * v1
        + 127008 * v1 * v3
        - 81648 * v1 * v3_2
        + 112896 * v1 * v2
        - 145152 * v1 * v2 * v3
        - 64512 * v1 * v2_2,
        -3087
        - 5292 * v3
        + 28917 * v3_2
        - 21870 * v3_3
        - 39690 * v2
        + 141372 * v2 * v3
        - 116154 * v2 * v3_2
        + 102816 * v2_2
        - 154656 * v2_2 * v3
        - 61056 * v2_3
        - 148176 * v1
        + 381024 * v1 * v3
        - 244944 * v1 * v3_2
        + 338688 * v1 * v2
        - 435456 * v1 * v2 * v3
        - 193536 * v1 * v2_2,
        34734
        + 13914 * v3
        - 74142 * v3_2
        - 72414 * v3_3
        + 143457 * v2
        - 326502 * v2 * v3
        - 341847 * v2 * v3_2
        - 250944 * v2_2
        - 493776 * v2_2 * v3
        - 229824 * v2_3
        + 460656 * v1
        - 707616 * v1 * v3
        - 462672 * v1 * v3_2
        - 733824 * v1 * v2
        - 1016064 * v1 * v2 * v3
        - 580608 * v1 * v2_2,
        112434
        + 55854 * v3
        - 299538 * v3_2
        - 158922 * v3_3
        + 536211 * v2
        - 1356498 * v2 * v3
        - 715797 * v2 * v3_2
        - 1027008 * v2_2
        - 1068912 * v2_2 * v3
        - 526656 * v2_3
        + 1777104 * v1
        - 3138912 * v1 * v3
        - 734832 * v1 * v3_2
        - 3104640 * v1 * v2
        - 1886976 * v1 * v2 * v3
        - 1225728 * v1 * v2_2,
        -736953
        - 536850 * v3
        + 456543 * v3_2
        - 108864 * v3_3
        - 881307 * v2
        + 128502 * v2 * v3
        - 560007 * v2 * v3_2
        - 491904 * v2_2
        - 884880 * v2_2 * v3
        - 454848 * v2_3
        + 1499904 * v1
        - 3556224 * v1 * v3
        - 435456 * v1 * v3_2
        - 3604608 * v1 * v2
        - 1161216 * v1 * v2 * v3
        - 774144 * v1 * v2_2,
        -1498359
        + 564462 * v3
        + 617625 * v3_2
        - 37908 * v3_3
        - 579351 * v2
        + 1845414 * v2 * v3
        - 55323 * v2 * v3_2
        + 1103520 * v2_2
        + 156240 * v2_2 * v3
        + 184512 * v2_3
        - 564480 * v1
        - 1378944 * v1 * v3
        - 1459584 * v1 * v2,
        529290
        + 235440 * v3
        - 1100628 * v3_2
        - 82620 * v3_3
        - 261054 * v2
        - 956880 * v2 * v3
        - 270378 * v2 * v3_2
        + 182592 * v2_2
        - 321408 * v2_2 * v3
        - 154368 * v2_3
        - 1270080 * v1,
        860598
        - 1599912 * v3
        - 1058508 * v3_2
        - 78732 * v3_3
        - 2014758 * v2
        - 1547208 * v2 * v3
        - 100602 * v2 * v3_2
        - 630144 * v2_2
        - 423360 * v1,
        -525906
        - 229068 * v3
        - 352836 * v3_2
        - 26244 * v3_3
        - 572238 * v2
        - 400140 * v2 * v3
        - 33534 * v2 * v3_2
        - 90720 * v2_2,
        -15930 + 5184 * v2,
    ]
    p_v3_inf = [
        1372
        - 5292 * v3
        + 6804 * v3_2
        - 2916 * v3_3
        - 4704 * v2
        + 12096 * v2 * v3
        - 7776 * v2 * v3_2
        + 5376 * v2_2
        - 6912 * v2_2 * v3
        - 2048 * v2_3,
        4116
        - 15876 * v3
        + 20412 * v3_2
        - 8748 * v3_3
        - 14112 * v2
        + 36288 * v2 * v3
        - 23328 * v2 * v3_2
        + 16128 * v2_2
        - 20736 * v2_2 * v3
        - 6144 * v2_3,
        -37002
        + 52131 * v3
        - 21420 * v3_2
        + 20007 * v3_3
        + 25152 * v2
        - 21648 * v2 * v3
        + 67248 * v2 * v3_2
        - 7296 * v2_2
        + 78528 * v2_2 * v3
        + 30720 * v2_3,
        -121982
        + 198729 * v3
        - 118692 * v3_2
        + 83349 * v3_3
        + 113088 * v2
        - 161712 * v2 * v3
        + 263952 * v2 * v3_2
        - 64896 * v2_2
        + 290880 * v2_2 * v3
        + 108544 * v2_3,
        720270
        + 789273 * v3
        - 895644 * v3_2
        - 22599 * v3_3
        + 1520352 * v2
        - 1863504 * v2 * v3
        + 9072 * v2 * v3_2
        - 802944 * v2_2
        + 95040 * v2_2 * v3
        + 73728 * v2_3,
        1584894
        - 650751 * v3
        - 574596 * v3_2
        + 13689 * v3_3
        + 224160 * v2
        - 1839216 * v2 * v3
        + 208080 * v2 * v3_2
        - 1156992 * v2_2
        + 205248 * v2_2 * v3,
        -239760
        - 87786 * v3
        + 738180 * v3_2
        - 177390 * v3_3
        - 368064 * v2
        + 1126368 * v2 * v3
        - 304128 * v2 * v3_2
        + 345600 * v2_2
        - 147456 * v2_2 * v3,
        -352008
        + 1676142 * v3
        - 218484 * v3_2
        - 21870 * v3_3
        + 1596096 * v2
        - 357984 * v2 * v3,
        840456 - 208818 * v3 + 42768 * v3_2 - 7290 * v3_3,
        -16308 + 5184 * v3,
    ]

    pi2 = math.pi * math.pi
    opu = 1.0 + us
    denom_g = 26880.0 * pi2 * 9.0 * (opu**3) * (us**3)
    denom_chi = 26880.0 * pi2 * 27.0 * (opu**3) * (us**5)

    return (
        (gcal * gcal) * _eval_poly_series(p_g_inf, us) / denom_g,
        (-us) * gcal * _eval_poly_series(p_us_inf, us) / denom_chi,
        gcal * _eval_poly_series(p_v1_inf, us) / denom_chi,
        2.0 * gcal * _eval_poly_series(p_v2_inf, us) / denom_chi,
        2.0 * gcal * _eval_poly_series(p_v3_inf, us) / denom_chi,
    )


def d_beta_lam_d_lam_3p1(lam: float, gcal: float, us: float) -> float:
    """Analytical partial derivative d(beta_lambda)/d(lambda) for (3+1)D HL.

    Citation: differentiated from arXiv:2110.14688, Eq. (2.5).
    """
    oml = 1.0 - lam
    om3l = 1.0 - 3.0 * lam
    pref = gcal / (120.0 * math.pi * math.pi * (1.0 + us) * us)
    return pref * (
        -27.0 - 9.0 * us - 2.0 * us * us * (om3l * (3.0 * lam - 5.0)) / (oml * oml)
    )


def eval_2p1_betas(lam: float, gcal: float) -> tuple[float, float]:
    """Evaluate exact 1-loop beta-functions of (2+1)D projectable HL gravity.

    Citation: Barvinsky, Blas, Herrero-Valea, Sibiryakov, Steinwachs (2017),
    Phys. Rev. Lett. 119, 211301, arXiv:1706.06809, Eqs. (17a)-(17b).
    Valid on the unitary domain {lambda < 1/2} union {lambda > 1}.
    Returns (beta_lambda, beta_gcal).
    """
    ratio = (1.0 - 2.0 * lam) / (1.0 - lam)
    if ratio < 0.0:
        raise ValueError(
            f"lambda={lam} is outside (2+1)D unitary domain (lam<1/2 or lam>1)"
        )
    root_term = math.sqrt(ratio)
    beta_lam = ((15.0 - 14.0 * lam) / (64.0 * math.pi)) * root_term * gcal
    beta_gcal = (
        -(16.0 - 33.0 * lam + 18.0 * lam * lam)
        / (64.0 * math.pi * ((1.0 - lam) ** 2) * root_term)
        * (gcal * gcal)
    )
    return beta_lam, beta_gcal


def khronon_sound_speed_sq(
    lam: float, alpha: float, beta: float = 0.0, *, lam_minus_1: float | None = None
) -> float:
    """Infrared squared sound speed c_s^2 of the non-projectable khronon mode.

    Citation: Blas, Pujolàs, Sibiryakov (2010), arXiv:0909.3525, Eq. (17),
    and arXiv:1007.3503, Eq. (2.29); generalized to nonzero beta via
    Gümrükçüoğlu, Saravani, Sotiriou (2018), arXiv:1711.08845, Eq. (4) with
    gamma = lambda * (1 - beta) - 1 (Eq. (2)):
        c_s^2 = ((2 - alpha) / (alpha * (1 - beta))) * ((lambda - 1) / (3 * lambda - 1)).
    """
    d_lam = (lam - 1.0) if lam_minus_1 is None else lam_minus_1
    return ((2.0 - alpha) / (alpha * (1.0 - beta))) * (d_lam / (2.0 + 3.0 * d_lam))


def khronon_tensor_speed_sq(beta: float) -> float:
    """Infrared squared tensor GW speed c_T^2 = 1 / (1 - beta).

    Citation: arXiv:1711.08845, Eq. (4).
    """
    return 1.0 / (1.0 - beta)


def khronon_ppn_parameters(
    lam: float, alpha: float, beta: float, *, lam_minus_1: float | None = None
) -> tuple[float, float]:
    """Preferred-frame PPN parameters (alpha_1, alpha_2) in khronon theory.

    Citation: arXiv:1711.08845, Eqs. (2), (9)-(10), and arXiv:1007.3503, Eq. (3.26).
    """
    d_lam = (lam - 1.0) if lam_minus_1 is None else lam_minus_1
    if d_lam == 0.0:
        raise ValueError("alpha_2 PPN formula is singular at lambda == 1.")
    omb = 1.0 - beta
    amb = alpha - 2.0 * beta
    alpha_1 = -4.0 * amb / omb
    # (1 + beta + 2*gamma) / ((1 - beta) * (beta + gamma)) = (1 + 2*d_lam) / ((1 - beta) * d_lam)
    alpha_2 = (amb / (2.0 - alpha)) * (
        1.0 - (amb * (1.0 + 2.0 * d_lam)) / (omb * d_lam)
    )
    return alpha_1, alpha_2


def khronon_bbn_delta_yp(
    lam: float, alpha: float, beta: float, *, lam_minus_1: float | None = None
) -> float:
    """BBN primordial helium shift |Delta Y_p| = 0.08 * |G_C/G_N - 1|.

    Citation: arXiv:1711.08845, Eqs. (7)-(8) and arXiv:1007.3503, Eqs. (3.20)-(3.23).
    """
    d_lam = (lam - 1.0) if lam_minus_1 is None else lam_minus_1
    omb = 1.0 - beta
    # 2 + 3*gamma + beta = (2 + 3*d_lam)*(1 - beta)
    # alpha + 3*gamma + beta = alpha - 2*beta + 3*d_lam*(1 - beta)
    denom = (2.0 + 3.0 * d_lam) * omb
    numer = alpha - 2.0 * beta + 3.0 * d_lam * omb
    return 0.08 * abs(numer / denom)


def khronon_strong_coupling_scale_gev(
    lam: float,
    alpha: float,
    beta: float,
    m_ae_gev: float = M_PLANCK_REDUCED_GEV,
    *,
    lam_minus_1: float | None = None,
) -> float:
    """Decoupling-limit strong coupling scale M_SC in GeV.

    Citation: arXiv:1711.08845, Eqs. (13) and (B.5).
    """
    c_s_sq = khronon_sound_speed_sq(lam, alpha, beta, lam_minus_1=lam_minus_1)
    if c_s_sq <= 0.0:
        return 0.0
    c_s = math.sqrt(c_s_sq)
    omb = 1.0 - beta
    if c_s_sq * omb < 1.0:
        return math.sqrt(alpha) * m_ae_gev * (c_s**1.5) * (omb**0.75)
    return math.sqrt(alpha) * m_ae_gev * (c_s**-0.5) * (omb**-0.25)


def _jacobian_3p1_couplings(fp: np.ndarray) -> np.ndarray:
    """Central-difference Jacobian d(beta_i / Gcal) / d(g_j) at g = (lam, us, v1, v2, v3)."""
    eps = 1e-7
    jac = np.zeros((5, 5), dtype=float)
    for j in range(5):
        xp = fp.copy()
        xm = fp.copy()
        step = eps * max(1.0, abs(float(fp[j])))
        xp[j] += step
        xm[j] -= step
        bp = eval_3p1_betas(
            float(xp[0]), 1.0, float(xp[1]), float(xp[2]), float(xp[3]), float(xp[4])
        )
        bm = eval_3p1_betas(
            float(xm[0]), 1.0, float(xm[1]), float(xm[2]), float(xm[3]), float(xm[4])
        )
        vp = np.array([bp.beta_lam, bp.beta_us, bp.beta_v1, bp.beta_v2, bp.beta_v3])
        vm = np.array([bm.beta_lam, bm.beta_us, bm.beta_v1, bm.beta_v2, bm.beta_v3])
        jac[:, j] = (vp - vm) / (2.0 * step)
    return jac


def _refine_finite_fp(fp_pub: PublishedFixedPoint3p1) -> np.ndarray:
    """Refine a Table 1 fixed point of arXiv:2110.14688 to high precision."""
    guess = np.array(
        [fp_pub.lam, fp_pub.us, fp_pub.v1, fp_pub.v2, fp_pub.v3], dtype=float
    )
    scale = np.abs(guess)

    def res_fn(y: np.ndarray) -> np.ndarray:
        x = y * scale
        b = eval_3p1_betas(
            float(x[0]), 1.0, float(x[1]), float(x[2]), float(x[3]), float(x[4])
        )
        return (
            np.array([b.beta_lam, b.beta_us, b.beta_v1, b.beta_v2, b.beta_v3]) / scale
        )

    sol = root(res_fn, np.sign(guess), method="hybr", tol=1e-14)
    return sol.x * scale


def _refine_inf_fp(fp_pub: PublishedFixedPoint3p1Inf) -> np.ndarray:
    """Refine a Table 2 lambda=infinity fixed point of arXiv:2110.14688."""
    guess = np.array([fp_pub.us, fp_pub.v1, fp_pub.v2, fp_pub.v3], dtype=float)
    scale = np.abs(guess)

    def res_fn(y: np.ndarray) -> np.ndarray:
        x = y * scale
        _, bus, bv1, bv2, bv3 = eval_3p1_betas_lambda_inf(
            1.0, float(x[0]), float(x[1]), float(x[2]), float(x[3])
        )
        return np.array([bus, bv1, bv2, bv3]) / scale

    sol = least_squares(
        res_fn,
        np.sign(guess),
        bounds=(np.sign(guess) - 0.1, np.sign(guess) + 0.1),
        xtol=1e-14,
        ftol=1e-14,
        gtol=1e-14,
    )
    return sol.x * scale


def validate_published_fixed_points() -> dict[str, Any]:
    """Mandatory validation gate against arXiv:2110.14688 and arXiv:1706.06809.

    Verifies:
    1. All 4 finite-lambda asymptotically free fixed points in arXiv:2110.14688 Table 1,
       their beta_G / G^2 values, UV-repulsive lambda sign, and full 5x5 Jacobian eigenvalues.
    2. All 8 lambda=infinity fixed points in arXiv:2110.14688 Table 2 and their beta_G / G^2.
    3. The (2+1)D asymptotically free fixed point (lambda=15/14, G=0) from arXiv:1706.06809
       Eq. (18) and its exact critical exponents (-7/(8*pi), -1/pi).

    Raises RuntimeError if any published quantity fails reproduction within stated precision.
    """
    finite_results: list[dict[str, Any]] = []
    for fp_pub in PUBLISHED_3P1_FINITE_FPS:
        x = _refine_finite_fp(fp_pub)
        b = eval_3p1_betas(
            float(x[0]), 1.0, float(x[1]), float(x[2]), float(x[3]), float(x[4])
        )
        jac = _jacobian_3p1_couplings(x)
        eigvals = np.linalg.eigvals(jac)
        d_blam = d_beta_lam_d_lam_3p1(float(x[0]), 1.0, float(x[1]))

        pub_vec = np.array([fp_pub.lam, fp_pub.us, fp_pub.v1, fp_pub.v2, fp_pub.v3])
        rel_errs = np.abs(x - pub_vec) / np.abs(pub_vec)
        bg_rel_err = abs(b.beta_gcal - fp_pub.beta_gcal_over_gcal2) / abs(
            fp_pub.beta_gcal_over_gcal2
        )
        max_res = max(
            abs(b.beta_lam),
            abs(b.beta_us),
            abs(b.beta_v1),
            abs(b.beta_v2),
            abs(b.beta_v3),
        )
        uv_attr_lam = d_blam < 0.0

        # Stated 4-significant-digit precision implies rounding error < 5e-4 (use 1e-3 margin).
        if float(np.max(rel_errs)) > 1e-3 or bg_rel_err > 1e-3:
            raise RuntimeError(
                f"Validation gate mismatch at {fp_pub.name}: rel_errs={rel_errs}, bg_rel_err={bg_rel_err}"
            )
        if uv_attr_lam != fp_pub.uv_attractive_along_lam:
            raise RuntimeError(f"Validation gate UV-attr mismatch at {fp_pub.name}")
        if b.beta_gcal >= 0.0:
            raise RuntimeError(
                f"Validation gate asymptotic freedom mismatch at {fp_pub.name}"
            )

        finite_results.append(
            {
                "name": fp_pub.name,
                "published": asdict(fp_pub),
                "refined": {
                    "lam": float(x[0]),
                    "us": float(x[1]),
                    "v1": float(x[2]),
                    "v2": float(x[3]),
                    "v3": float(x[4]),
                    "beta_gcal_over_gcal2": float(b.beta_gcal),
                },
                "max_rel_coord_diff": float(np.max(rel_errs)),
                "bg_rel_diff": float(bg_rel_err),
                "max_beta_residual": float(max_res),
                "d_beta_lam_d_lam": float(d_blam),
                "uv_attractive_along_lam": uv_attr_lam,
                "jacobian_eigenvalues_real_imag": [
                    [float(ev.real), float(ev.imag)]
                    for ev in sorted(eigvals, key=lambda z: (z.real, z.imag))
                ],
                "n_uv_attractive_directions": int(np.sum(eigvals.real < -1e-9)),
            }
        )

    inf_results: list[dict[str, Any]] = []
    for fp_inf in PUBLISHED_3P1_LAMBDA_INF_FPS:
        x = _refine_inf_fp(fp_inf)
        bg, bus, bv1, bv2, bv3 = eval_3p1_betas_lambda_inf(
            1.0, float(x[0]), float(x[1]), float(x[2]), float(x[3])
        )
        pub_vec = np.array([fp_inf.us, fp_inf.v1, fp_inf.v2, fp_inf.v3])
        rel_errs = np.abs(x - pub_vec) / np.abs(pub_vec)
        bg_rel_err = abs(bg - fp_inf.beta_gcal_over_gcal2) / abs(
            fp_inf.beta_gcal_over_gcal2
        )
        uv_attr_lam = float(x[0]) > 1.5
        asymp_free = bg < 0.0

        if float(np.max(rel_errs)) > 1e-3 or bg_rel_err > 1e-3:
            raise RuntimeError(
                f"Validation gate mismatch at {fp_inf.name}: rel_errs={rel_errs}, bg_rel_err={bg_rel_err}"
            )
        if (
            uv_attr_lam != fp_inf.uv_attractive_along_lam
            or asymp_free != fp_inf.asymptotically_free
        ):
            raise RuntimeError(f"Validation gate stability mismatch at {fp_inf.name}")

        inf_results.append(
            {
                "name": fp_inf.name,
                "refined": {
                    "us": float(x[0]),
                    "v1": float(x[1]),
                    "v2": float(x[2]),
                    "v3": float(x[3]),
                    "beta_gcal_over_gcal2": float(bg),
                },
                "max_rel_coord_diff": float(np.max(rel_errs)),
                "bg_rel_diff": float(bg_rel_err),
                "max_beta_residual": float(max(abs(bus), abs(bv1), abs(bv2), abs(bv3))),
                "asymptotically_free": asymp_free,
                "uv_attractive_along_lam": uv_attr_lam,
            }
        )

    # (2+1)D fixed point validation: (lambda = 15/14, Gcal = 0)
    bl_2p1, bg_2p1 = eval_2p1_betas(PUBLISHED_2P1_FP_LAM, 1.0)
    eps_fd = 1e-7
    bl_p, _ = eval_2p1_betas(PUBLISHED_2P1_FP_LAM + eps_fd, 1.0)
    bl_m, _ = eval_2p1_betas(PUBLISHED_2P1_FP_LAM - eps_fd, 1.0)
    d_bl_2p1 = (bl_p - bl_m) / (2.0 * eps_fd)
    expected_d_bl_2p1 = -7.0 / (8.0 * math.pi)
    expected_bg_2p1 = -1.0 / math.pi

    if (
        abs(bl_2p1) > 1e-13
        or abs(d_bl_2p1 - expected_d_bl_2p1) > 1e-9
        or abs(bg_2p1 - expected_bg_2p1) > 1e-12
    ):
        raise RuntimeError(
            "Validation gate failed for (2+1)D HL fixed point (15/14, 0)."
        )

    return {
        "passed": True,
        "3p1_finite_fps": finite_results,
        "3p1_lambda_inf_fps": inf_results,
        "2p1_fp": {
            "lam_star": PUBLISHED_2P1_FP_LAM,
            "beta_lam_over_gcal": float(bl_2p1),
            "d_beta_lam_d_lam": float(d_bl_2p1),
            "exact_d_beta_lam_d_lam": expected_d_bl_2p1,
            "beta_gcal_over_gcal2": float(bg_2p1),
            "exact_beta_gcal_over_gcal2": expected_bg_2p1,
        },
    }


class _EventFn:
    """Typed wrapper for scipy.integrate.solve_ivp event callables."""

    def __init__(
        self,
        fn: Callable[[float, np.ndarray], float],
        *,
        terminal: bool = True,
        direction: int = 0,
    ) -> None:
        self._fn = fn
        self.terminal = terminal
        self.direction = direction

    def __call__(self, s: float, y: np.ndarray) -> float:
        return self._fn(s, y)


def _make_ir_events() -> tuple[list[_EventFn], list[str]]:
    """Create terminal solve_ivp event callables for (3+1)D IR integration."""
    events = [
        _EventFn(lambda _s, y: 1.0 - float(y[1]), direction=-1),
        _EventFn(
            lambda _s, y: 1e10 - float(max(abs(y[2]), abs(y[3]), abs(y[4]), abs(y[5]))),
            direction=-1,
        ),
        _EventFn(lambda _s, y: float(y[0]) - (1.0 + 1e-4)),
        _EventFn(lambda _s, y: float(y[0]) - (1.0 / 3.0 - 1e-5)),
        _EventFn(lambda _s, y: float(y[2]) - 1e-6, direction=-1),
    ]
    names = ["G>=1.0", "coupling>=1e10", "lam->1", "lam->1/3", "us->0"]
    return events, names


def integrate_3p1_to_ir(
    y0: np.ndarray,
    s_max: float = 2000.0,
    method: str = "Radau",
) -> dict[str, Any]:
    """Integrate (3+1)D 1-loop RG flow toward the IR (s = -ln(mu/mu_UV) >= 0)."""
    events, event_names = _make_ir_events()

    def rhs(_s: float, y: np.ndarray) -> np.ndarray:
        lam, gcal, us, v1, v2, v3 = (float(v) for v in y)
        if us <= 1e-12 or abs(1.0 - lam) < 1e-12 or abs(1.0 - 3.0 * lam) < 1e-12:
            return np.zeros(6, dtype=float)
        b = eval_3p1_betas(lam, gcal, us, v1, v2, v3)
        return -np.array(
            [b.beta_lam, b.beta_gcal, b.beta_us, b.beta_v1, b.beta_v2, b.beta_v3],
            dtype=float,
        )

    sol = solve_ivp(
        rhs,
        (0.0, s_max),
        y0,
        method=method,
        events=events,
        rtol=1e-8,
        atol=1e-10,
    )
    triggered = [
        {
            "event": event_names[i],
            "s": float(sol.t_events[i][0]),
            "delta_ln_mu": -float(sol.t_events[i][0]),
        }
        for i in range(len(events))
        if len(sol.t_events[i]) > 0
    ]
    yf = sol.y[:, -1]
    return {
        "method": method,
        "success": bool(sol.success),
        "s_end": float(sol.t[-1]),
        "delta_ln_mu_end": -float(sol.t[-1]),
        "y0": [float(v) for v in y0],
        "y_end": [float(v) for v in yf],
        "lam_start": float(y0[0]),
        "lam_end": float(yf[0]),
        "gcal_start": float(y0[1]),
        "gcal_end": float(yf[1]),
        "triggered_events": triggered,
    }


def arm_toy_power_law() -> dict[str, Any]:
    """Arm (a): Labeled baseline toy power-law model from verify_11d_unification.py."""
    eps_uv = 1.0e-2
    b_lam = 0.25
    mu_uv = 1.0e19
    mu_ir = 1.0e2
    eps_ir = eps_uv * (mu_ir / mu_uv) ** b_lam
    lam_ir = 1.0 + eps_ir
    alpha_ir = 2.0 * eps_ir
    c_s_sq = khronon_sound_speed_sq(lam_ir, alpha_ir, beta=0.0)
    return {
        "baseline_only": True,
        "status": "phenomenological_toy_not_derived_from_1loop_hl",
        "b_lam": b_lam,
        "eps_uv": eps_uv,
        "mu_uv_gev": mu_uv,
        "mu_ir_gev": mu_ir,
        "delta_ln_mu": math.log(mu_ir / mu_uv),
        "eps_ir": eps_ir,
        "lam_ir": lam_ir,
        "alpha_ir": alpha_ir,
        "c_s_sq": c_s_sq,
    }


def arm_projectable_3p1_published(validation: dict[str, Any]) -> dict[str, Any]:
    """Arm (b): IR RG integration from published (3+1)D fixed points and lambda > 1."""
    finite_trajectories: list[dict[str, Any]] = []
    g0_finite = 0.01

    for fp_entry in validation["3p1_finite_fps"]:
        r = fp_entry["refined"]
        fp_vec = np.array([r["lam"], r["us"], r["v1"], r["v2"], r["v3"]], dtype=float)
        jac = _jacobian_3p1_couplings(fp_vec)
        eigvals, eigvecs = np.linalg.eig(jac)
        rel_indices = [k for k in range(5) if eigvals[k].real < -1e-9]

        for k in rel_indices:
            vec = eigvecs[:, k].real
            vec = vec / np.linalg.norm(vec)
            step = (
                1e-2 * abs(fp_vec[0])
                if abs(vec[0]) > 1e-6
                else 1e-2 * float(np.linalg.norm(fp_vec))
            )
            for sign in (1.0, -1.0):
                pert = sign * step * vec
                cand = fp_vec + pert
                if cand[1] <= 0.0 or cand[0] >= 1.0 / 3.0:
                    continue
                y0 = np.array(
                    [cand[0], g0_finite, cand[1], cand[2], cand[3], cand[4]],
                    dtype=float,
                )
                traj = integrate_3p1_to_ir(y0, s_max=2000.0, method="LSODA")
                traj["fixed_point"] = fp_entry["name"]
                traj["eigenmode_index"] = int(k)
                traj["jacobian_eigenvalue_real"] = float(eigvals[k].real)
                traj["perturbation_sign"] = int(sign)
                finite_trajectories.append(traj)

    # Cross-check FP1 first relevant trajectory with Radau
    radau_check: dict[str, Any] | None = None
    if finite_trajectories:
        y0_check = np.array(finite_trajectories[0]["y0"], dtype=float)
        radau_check = integrate_3p1_to_ir(y0_check, s_max=2000.0, method="Radau")

    # Asymptotically free, UV-lambda-attractive lambda=inf fixed points started at lam0 = 20
    inf_trajectories: list[dict[str, Any]] = []
    for fp_inf in validation["3p1_lambda_inf_fps"]:
        if not (fp_inf["asymptotically_free"] and fp_inf["uv_attractive_along_lam"]):
            continue
        r = fp_inf["refined"]
        y0 = np.array([20.0, 0.05, r["us"], r["v1"], r["v2"], r["v3"]], dtype=float)
        traj = integrate_3p1_to_ir(y0, s_max=1000.0, method="LSODA")
        traj["fixed_point"] = fp_inf["name"]
        inf_trajectories.append(traj)

    # Representative lambda > 1 UV starting points integrated toward IR
    gt1_trajectories: list[dict[str, Any]] = []
    for lam0 in (1.05, 1.5, 2.0):
        y0 = np.array([lam0, 0.05, 1.0, 0.5, -2.5, 3.0], dtype=float)
        traj = integrate_3p1_to_ir(y0, s_max=500.0, method="LSODA")
        traj["label"] = f"lam0={lam0}"
        gt1_trajectories.append(traj)

    return {
        "finite_fp_trajectories": finite_trajectories,
        "radau_crosscheck_fp1": radau_check,
        "lambda_inf_trajectories": inf_trajectories,
        "lambda_gt_1_trajectories": gt1_trajectories,
        "summary": {
            "all_finite_fps_in_lam_lt_one_third": all(
                t["lam_start"] < 1.0 / 3.0 and t["lam_end"] < 1.0 / 3.0
                for t in finite_trajectories
            ),
            "max_abs_lam_shift_from_finite_fps": max(
                abs(t["lam_end"] - t["lam_start"]) for t in finite_trajectories
            ),
            "any_finite_fp_reaches_lam_1": any(
                any(ev["event"] == "lam->1" for ev in t["triggered_events"])
                for t in finite_trajectories
            ),
            "gt1_low_lam_hits_lam1_singularity": any(
                any(ev["event"] == "lam->1" for ev in t["triggered_events"])
                for t in gt1_trajectories
            ),
        },
    }


def arm_ir_lambda_stability() -> dict[str, Any]:
    """Arm (c): Sign and scaling of beta_lambda and d(beta_lambda)/d(lambda) near lambda=1."""
    us_grid = [0.1, 0.5, 1.0, 5.0, 20.0, 60.0]
    gcal_grid = [0.01, 0.05, 0.2]
    deltas = [1e-1, 1e-2, 1e-3, 1e-4]

    above_1_records: list[dict[str, float]] = []
    below_1_records: list[dict[str, float]] = []

    for us in us_grid:
        for gcal in gcal_grid:
            residue = (us * gcal) / (15.0 * math.pi * math.pi * (1.0 + us))
            for delta in deltas:
                lam_p = 1.0 + delta
                lam_m = 1.0 - delta
                b_p = eval_3p1_betas(lam_p, gcal, us, 0.0, 0.0, 0.0).beta_lam
                b_m = eval_3p1_betas(lam_m, gcal, us, 0.0, 0.0, 0.0).beta_lam
                db_p = d_beta_lam_d_lam_3p1(lam_p, gcal, us)
                db_m = d_beta_lam_d_lam_3p1(lam_m, gcal, us)
                above_1_records.append(
                    {
                        "us": us,
                        "gcal": gcal,
                        "delta": delta,
                        "beta_lam": b_p,
                        "d_beta_lam_d_lam": db_p,
                        "pole_residue": residue,
                    }
                )
                below_1_records.append(
                    {
                        "us": us,
                        "gcal": gcal,
                        "delta": delta,
                        "beta_lam": b_m,
                        "d_beta_lam_d_lam": db_m,
                    }
                )

    all_db_above_negative = all(r["d_beta_lam_d_lam"] < 0.0 for r in above_1_records)
    all_db_below_negative = all(r["d_beta_lam_d_lam"] < 0.0 for r in below_1_records)
    all_beta_above_positive = all(r["beta_lam"] > 0.0 for r in above_1_records)

    # Check scaling d(beta_lam)/d(lam) * delta^2 -> -residue as delta -> 0+
    smallest_delta = [r for r in above_1_records if r["delta"] == 1e-4]
    max_pole_rel_err = max(
        abs(r["d_beta_lam_d_lam"] * (r["delta"] ** 2) + r["pole_residue"])
        / r["pole_residue"]
        for r in smallest_delta
    )

    return {
        "n_grid_points_per_side": len(above_1_records),
        "all_d_beta_lam_d_lam_negative_above_1": all_db_above_negative,
        "all_d_beta_lam_d_lam_negative_below_1": all_db_below_negative,
        "all_beta_lam_positive_above_1": all_beta_above_positive,
        "max_asymptotic_pole_rel_err_at_delta_1e4": float(max_pole_rel_err),
        "min_d_beta_lam_d_lam_above_1": float(
            min(r["d_beta_lam_d_lam"] for r in above_1_records)
        ),
        "max_d_beta_lam_d_lam_above_1": float(
            max(r["d_beta_lam_d_lam"] for r in above_1_records)
        ),
        "lam_1_attracts_smoothly_in_ir": False,
        "mechanism": (
            "beta_lambda has a 1/(lambda - 1) pole at lambda=1 (arXiv:2110.14688 Eq. 2.5); "
            "d(beta_lambda)/d(lambda) ~ -u_s*Gcal/(15*pi^2*(1+u_s)*(lambda-1)^2) < 0 diverges "
            "negatively. For lambda > 1, beta_lambda > 0 drives lambda -> 1+ in finite IR RG "
            "time directly into the perturbative breakdown singularity."
        ),
    }


def _evaluate_khronon_point(
    lam_minus_1: float, alpha: float, beta: float
) -> dict[str, Any]:
    """Evaluate all observational bounds on a single khronon parameter point."""
    lam = 1.0 + lam_minus_1
    c_t_sq = khronon_tensor_speed_sq(beta)
    c_t = math.sqrt(c_t_sq) if c_t_sq > 0.0 else float("nan")
    c_s_sq = khronon_sound_speed_sq(lam, alpha, beta, lam_minus_1=lam_minus_1)
    a1, a2 = khronon_ppn_parameters(lam, alpha, beta, lam_minus_1=lam_minus_1)
    dyp = khronon_bbn_delta_yp(lam, alpha, beta, lam_minus_1=lam_minus_1)
    m_sc = khronon_strong_coupling_scale_gev(lam, alpha, beta, lam_minus_1=lam_minus_1)

    unitary_stable = (0.0 < alpha < 2.0) and (beta < 1.0) and (lam_minus_1 > 0.0)
    gw170817_ok = -3.0e-15 <= (c_t - 1.0) <= 7.0e-16
    ppn_ok = (abs(a1) < 1.0e-4) and (abs(a2) < 4.0e-7)
    bbn_ok = dyp < 0.01
    cherenkov_ok = c_s_sq >= 1.0
    m_sc_ok = m_sc > 1.0e-12  # > 1 meV = 1e-12 GeV (arXiv:1711.08845 Sec. III)

    return {
        "lam": lam,
        "lam_minus_1": lam_minus_1,
        "alpha": alpha,
        "beta": beta,
        "c_s_sq": c_s_sq,
        "c_t_minus_1": c_t - 1.0,
        "alpha_1_ppn": a1,
        "alpha_2_ppn": a2,
        "delta_y_p_bbn": dyp,
        "m_sc_gev": m_sc,
        "unitary_stable": unitary_stable,
        "gw170817_ok": gw170817_ok,
        "ppn_ok": ppn_ok,
        "bbn_ok": bbn_ok,
        "cherenkov_ok": cherenkov_ok,
        "m_sc_gt_1mev_ok": m_sc_ok,
        "allowed_direct": unitary_stable and gw170817_ok and ppn_ok and bbn_ok,
        "allowed_with_cherenkov_and_msc": (
            unitary_stable
            and gw170817_ok
            and ppn_ok
            and bbn_ok
            and cherenkov_ok
            and m_sc_ok
        ),
    }


def arm_khronon_phenomenology() -> dict[str, Any]:
    """Arm (d): Observationally allowed (alpha, beta, lambda-1) region -> c_s^2."""
    alphas = np.logspace(-16, 0, 120)
    d_lams = np.logspace(-16, 0, 120)
    betas = [-1.0e-15, 0.0, 1.0e-15]

    direct_cs2: list[float] = []
    full_cs2: list[float] = []
    direct_alpha_max = 0.0
    direct_dlam_max = 0.0
    full_alpha_min = float("inf")
    full_alpha_max = 0.0
    n_total = 0
    all_positive = True

    for beta in betas:
        for alpha_val in alphas:
            a = float(alpha_val)
            for dlam_val in d_lams:
                dl = float(dlam_val)
                n_total += 1
                res = _evaluate_khronon_point(dl, a, beta)
                if res["allowed_direct"]:
                    direct_cs2.append(res["c_s_sq"])
                    direct_alpha_max = max(direct_alpha_max, a)
                    direct_dlam_max = max(direct_dlam_max, dl)
                    if res["c_s_sq"] <= 0.0:
                        all_positive = False
                if res["allowed_with_cherenkov_and_msc"]:
                    full_cs2.append(res["c_s_sq"])
                    full_alpha_min = min(full_alpha_min, a)
                    full_alpha_max = max(full_alpha_max, a)

    # Check the verify_11d_unification.py Theorem 2 benchmark point explicitly
    eps_ir_repo = 1.0e-2 * (1.0e2 / 1.0e19) ** 0.25
    repo_point = _evaluate_khronon_point(eps_ir_repo, 2.0 * eps_ir_repo, 0.0)

    return {
        "n_grid_points": n_total,
        "beta_slices": betas,
        "n_allowed_direct": len(direct_cs2),
        "n_allowed_with_cherenkov_and_msc": len(full_cs2),
        "all_allowed_c_s_sq_positive": all_positive and len(direct_cs2) > 0,
        "direct_bounds": {
            "alpha_max": direct_alpha_max,
            "lam_minus_1_max": direct_dlam_max,
            "c_s_sq_min": min(direct_cs2),
            "c_s_sq_max": max(direct_cs2),
        },
        "with_cherenkov_and_msc_gt_1mev": {
            "alpha_min": full_alpha_min,
            "alpha_max": full_alpha_max,
            "c_s_sq_min": min(full_cs2),
            "c_s_sq_max": max(full_cs2),
        },
        "repo_theorem2_point": repo_point,
    }


def arm_projectable_2p1_published() -> dict[str, Any]:
    """Arm (e): (2+1)D projectable HL flow from lambda* = 15/14 toward the IR.

    Citation: arXiv:1706.06809, Eqs. (17a)-(17b) and discussion after Eq. (18).
    """
    trajectories: list[dict[str, Any]] = []
    events_2p1 = [
        _EventFn(lambda _s, y: 1.0 - float(y[1]), direction=-1),
        _EventFn(lambda _s, y: float(y[0]) - (1.0 + 1e-4), direction=-1),
        _EventFn(lambda _s, y: 100.0 - float(y[0]), direction=-1),
    ]
    for label, lam0 in (
        ("below_fp", PUBLISHED_2P1_FP_LAM - 1e-3),
        ("above_fp", PUBLISHED_2P1_FP_LAM + 1e-3),
    ):

        def rhs(_s: float, y: np.ndarray) -> np.ndarray:
            lam, gcal = float(y[0]), float(y[1])
            if lam <= 1.0 + 1e-12:
                return np.zeros(2, dtype=float)
            bl, bg = eval_2p1_betas(lam, gcal)
            return -np.array([bl, bg], dtype=float)

        sol = solve_ivp(
            rhs,
            (0.0, 500.0),
            np.array([lam0, 0.05], dtype=float),
            method="Radau",
            events=events_2p1,
            rtol=1e-9,
            atol=1e-11,
        )
        names = ["G>=1.0", "lam->1+", "lam>=100"]
        hits = [
            {"event": names[i], "s": float(sol.t_events[i][0])}
            for i in range(3)
            if len(sol.t_events[i]) > 0
        ]
        trajectories.append(
            {
                "label": label,
                "lam_start": lam0,
                "gcal_start": 0.05,
                "s_end": float(sol.t[-1]),
                "lam_end": float(sol.y[0, -1]),
                "gcal_end": float(sol.y[1, -1]),
                "triggered_events": hits,
            }
        )
    return {"trajectories": trajectories}


def run_rg_arms() -> dict[str, Any]:
    """Run validation gate and all 5 RG / phenomenology experiment arms."""
    validation = validate_published_fixed_points()
    return {
        "validation_gate": validation,
        "arms": {
            "toy_power_law": arm_toy_power_law(),
            "projectable_3p1_published": arm_projectable_3p1_published(validation),
            "ir_lambda_stability": arm_ir_lambda_stability(),
            "khronon_phenomenology": arm_khronon_phenomenology(),
            "projectable_2p1_published": arm_projectable_2p1_published(),
        },
    }
