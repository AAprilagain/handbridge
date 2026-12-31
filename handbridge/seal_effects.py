"""Short, hand-anchored cel effects. Shapes are drawn in a 200-unit local space."""

from math import cos, pi, sin

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainterPath, QPen, QRadialGradient

from .effect_assets import draw_clip, draw_particle
from .seals import QUICK


def _glow(p, radius, color, alpha):
    grad = QRadialGradient(0, 0, radius)
    c = QColor(color)
    c.setAlpha(alpha)
    grad.setColorAt(0, c)
    c.setAlpha(0)
    grad.setColorAt(1, c)
    p.setBrush(grad)
    p.setPen(Qt.PenStyle.NoPen)
    p.drawEllipse(QPointF(), radius, radius)


def _shape(p, xy, color):
    path = QPainterPath(QPointF(*xy[0]))
    for point in xy[1:]:
        path.lineTo(*point)
    path.closeSubpath()
    p.fillPath(path, QColor(color))


def _streaks(p, t, ink, count, span):
    p.save()
    for i in range(count):
        p.rotate(360/count)
        r = 58 + 77*((t*1.8+i*.618) % 1)
        _shape(p, [(r, 0), (r+span, -2), (r+span*1.38, 0), (r+span, 2)], ink)
    p.restore()


def _blast(p, phase, size):
    """A hot leading flash gives way to a slower, expanding orange cloud."""
    if not 0 < phase < 1:
        return
    reach = 1 - (1-phase)**3
    d = size*(.42+.58*reach)
    draw_particle(p, "explosion04", 0, -14*phase, d, d, .91*(1-phase**2), 26*phase)
    draw_particle(p, "scorch_01", 0, 0, 1.48*d, 1.48*d, 1-phase*1.8, -11)
    draw_particle(p, "flash01", 0, 0, .76*d, .76*d, 1-phase*2.2)


def _firewall(p, t):
    _glow(p, 186, "#ff5312", 205)
    p.save()
    p.scale(.44+.74*min(1., t*3.8), 1.)
    for side in (-1, 1):
        draw_particle(p, "blackSmoke10", side*(65+76*t), -12-76*t,
                      212, 172, .75*t, side*35)
        # A single ignition front sweeps out from the centre of the wall.
        draw_particle(p, "flash01", side*min(160, t*380), 37-45*t,
                      160, 108, .95-t*1.75)
    if draw_clip(p, "wall", t, -126, -140, 252, 216):
        # Offset and mirror the flames so the wall fans out from the seal.
        for i, x in enumerate((-124, 126, -62, 65)):
            p.save()
            p.translate(x, 73)
            p.scale(-1 if i % 3 == 0 else 1, 1)
            h = 150 + 26*sin(t*8+i*3)
            draw_clip(p, "wall", (t+i*.23+.17) % 1., -100, -h, 200, h)
            p.restore()
        draw_clip(p, "sparks", t, -178, -153, 356, 219)
        p.restore()
        return
    for i, color in enumerate(("#8a1d13", "#f13a0a", "#ff8d11", "#ffe152", "#fff9b1")):
        path = QPainterPath(QPointF(-189, 53))
        width = 42
        for j in range(9):
            x = -189 + j*width
            h = (1.-abs(j-4)*.11)*(138-22*i)
            sway = sin(15*t+3*j)*17
            y = 51-h+9*sin(4*j-18*t+i*.34)
            path.cubicTo(x+10, 38, x-6, y+h*.31, x+9+sway, y)
            path.cubicTo(x+7, y+h*.25, x+37, y+h*.32, x+29, y+h*.63)
            path.quadTo(x+42, y+h*.37, x+width, 51)
        path.quadTo(0, 95-i*6, -189, 53)
        p.fillPath(path, QColor(color))
    p.restore()
    p.setPen(Qt.PenStyle.NoPen)
    for i in range(15):
        u = (i*.41+t*1.7) % 1
        x, y = (i-7)*23+sin(i+t*12)*15, 25-160*u
        _shape(p, [(x, y), (x+5, y-17), (x+6, y-4)], "#ffc239")


def _fireball(p, t):
    p.save()
    flight = min(1., t/.62)
    p.translate(-46+125*flight**2, 0)
    _glow(p, 164, "#ff4a0c", 244)
    if draw_clip(p, "fireball", t, -148, -148, 296, 296):
        _glow(p, 77, "#ffea69", 120)
        p.save()
        p.rotate(-85)
        draw_clip(p, "sparks", t, -134, -224, 268, 224, .86)
        p.restore()
        _blast(p, (t-.58)/.42, 314)
        p.restore()
        return
    p.scale(1.04, .95)
    # The leading edge stays round while the trailing edge shears into flames.
    for i, color in enumerate(("#851e13", "#f33608", "#ff7900", "#ffca27", "#fff89b")):
        r = 93-13*i
        start = -r*1.84
        path = QPainterPath(QPointF(0, -r))
        path.cubicTo(1.31*r, -r, 1.34*r, r, 0, r)
        for j in range(4):
            y = r*(1-j*.5)
            tip = start + r*(.27*cos(j*5+t*15+i*.5) + .25*abs(1.5-j))
            path.cubicTo(-r*.52, y, -r, y-r*.47, tip, y-r*.1)
            path.quadTo(-r*.93, y-r*.57, -r*.69, y-r*.52)
        path.quadTo(-r*.26, -r*.91, 0, -r)
        p.fillPath(path, QColor(color))
    p.setBrush(Qt.BrushStyle.NoBrush)
    for i in range(4):
        p.rotate(87+17*t)
        r = 65+7*sin(t*12+i*4)
        arc = QPainterPath(QPointF(r, -29))
        arc.cubicTo(r+9, 21, r-19, 55, r-36, 59)
        p.strokePath(arc, QPen(QColor("#fff680"), 3))
    p.restore()
    for i in range(12):
        x = 115-285*((i*.23+t*2) % 1)
        y = (-1)**i*(67+36*abs(sin(2*i+t*5)))
        _shape(p, [(x, y), (x-40, y+6), (x-9, y-3)], "#ff8822")


def _dragon_fire(p, t):
    # Linear flame travelling along a taut guide, distinct from the spherical cast.
    p.save()
    p.rotate(-12)
    p.setPen(QPen(QColor("#f8e8b8"), 1))
    p.drawLine(-330, 0, 330, 0)
    length = 146 + min(1., t*3.1)*315
    if draw_clip(p, "jet", t, -205, -98, length, 165):
        p.translate(-205 + length*.74, -10)
        _glow(p, 126, "#ff6511", 155)
        p.translate(length*.032, -18)
        _blast(p, (t-.29)/.6, 172)
        p.restore()
        return
    p.translate(-120+min(1., t*2.1)*270, 0)
    _glow(p, 103, "#ff5011", 230)
    for i, ink in enumerate(("#b62110", "#ff490a", "#ffae10", "#fff7a1")):
        h = 50-i*12
        path = QPainterPath(QPointF(45-i*4, 0))
        path.quadTo(18, -h, -18, -.8*h)
        for j in range(7):
            x = -18-54*j
            path.lineTo(x-70, -h*(1.4+.52*sin(j*5+t*30)))
            path.lineTo(x-54, -.60*h)
        for j in reversed(range(7)):
            x = -18-54*j
            path.lineTo(x-76, h*(1.3+.6*sin(j*2+t*33)))
            path.lineTo(x, .62*h)
        path.quadTo(15, h, 45-i*4, 0)
        p.fillPath(path, QColor(ink))
    p.restore()


def _lightning(p, t):
    _glow(p, 127, "#006cff", 234)
    # Branches snap to new angles at 16 Hz. Their origin stays on the seal.
    tick = int(t*15)
    draw_particle(p, "spark_01", 0, 0, 300, 268, .93, tick*47)
    for branch in range(3):
        angle = branch*60+14*sin(5*tick+branch)
        span = 281 + 35*sin(tick*2+branch*4)
        draw_particle(p, "spark_05", 0, 0, 135, span, .83-.48*t, angle)
    if draw_clip(p, "chidori", t, -223, -158, 446, 316):
        _glow(p, 55, "#5acbff", 196)
        _glow(p, 33, "#e8fcff", 255)
        _glow(p, 17, "#ffffff", 255)
        return
    p.save()
    for i in range(9):
        p.rotate(40+sin(i+t*9)*8)
        path = QPainterPath(QPointF())
        for j in range(1, 9):
            x = (16 + 5*sin(i*3))*j
            y = sin(i*7+j*4+t*32)*(6+j*1.8)
            path.lineTo(x, y)
            if j == 4:
                path.lineTo(x+12, y-17)
                path.lineTo(x+17, y-13)
                path.lineTo(x+31, y-36)
                path.moveTo(x, y)
        for width, c in [(11, "#55397dff"), (5, "#4aafff"), (1.85, "#f4ffff")]:
            p.strokePath(path, QPen(QColor(c), width, Qt.PenStyle.SolidLine,
                                    Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    p.restore()
    _glow(p, 82, "#42d5ff", 255)
    _glow(p, 58, "#e2feff", 255)
    _glow(p, 40, "#ffffff", 255)
    p.setBrush(QColor("#ffffff"))
    p.drawEllipse(QPointF(), 23., 23.)


def _cloud(p, x, y, r, spin):
    p.save()
    p.translate(x, y)
    p.rotate(spin)
    p.scale(r/60, r/60)
    cloud = QPainterPath(QPointF(56, 4))
    cloud.cubicTo(75, -9, 61, -42, 40, -39)
    cloud.cubicTo(46, -70, -8, -83, -19, -52)
    cloud.cubicTo(-47, -68, -67, -39, -57, -18)
    cloud.cubicTo(-86, -7, -70, 37, -44, 38)
    cloud.cubicTo(-43, 63, -7, 74, 8, 54)
    cloud.cubicTo(40, 79, 81, 35, 56, 4)
    fill = QLinearGradient(0, -60, 0, 60)
    fill.setColorAt(.12, QColor("#ffffff"))
    fill.setColorAt(.67, QColor("#f0f1f1"))
    fill.setColorAt(.68, QColor("#bec5cb"))
    fill.setColorAt(1., QColor("#89939e"))
    p.fillPath(cloud, fill)
    p.strokePath(cloud, QPen(QColor("#505564"), 2.2))
    line = QPainterPath(QPointF(-42, 36))
    line.cubicTo(-37, 16, -16, 13, -8, 27)
    line.cubicTo(-7, 18, 1, 11, 8, 15)
    p.strokePath(line, QPen(QColor("#8a93a1"), 2))
    p.restore()


def _smoke(p, t, summon=False):
    p.save()
    if summon:
        p.save()
        p.translate(0, 50)
        p.scale(1.36, .37)
        draw_particle(p, "twirl_03", 0, 0, 304, 304, .97, -230*t)
        draw_particle(p, "dirt_02", 0, 0, 345, 345, .87, -18)
        for i in range(5):
            p.rotate(72)
            _shape(p, [(0, 0), (57, -10), (88, 2), (103, -5), (145, 0), (89, 12)], "#161723")
            for j in range(8):
                x = 56+7*j
                p.setPen(QPen(QColor("#151724"), 3))
                p.drawLine(x, 0, x-7, int(22+12*sin(i+j)))
        p.restore()
        for side in (-1, 1):
            draw_particle(p, "whitePuff14", side*(42+115*t), 39-41*t,
                          143, 91, 1-t, side*57*t)
        if draw_clip(p, "summon", t, -98, -175, 196, 250):
            draw_clip(p, "clone", t, -142, -119, 284, 210, .85)
            p.restore()
            return
    else:
        # Leave the last quarter of the effect clear to reveal the two copies.
        smoke = min(1., max(0., (.72-t)/.25))
        for side in (-1, 1):
            drift = min(1., t/.72)
            x = side*(84+115*drift)
            draw_particle(p, "whitePuff03", x, 7-75*drift, 159, 170,
                          .82*smoke, side*62*drift)
            draw_particle(p, "whitePuff14", x, 37+10*drift, 108, 77,
                          .75*smoke, -side*45*drift)
        if draw_clip(p, "clone", t, -212, -117, 204, 196, smoke):
            p.scale(-1, 1)
            draw_clip(p, "clone", min(1., t*1.06), -218, -128, 215, 210, smoke)
            p.restore()
            return
    for sign in (-1, 1):
        p.save()
        p.scale(sign, 1)
        p.translate(24 if summon else 108, 4)
        for i in range(6):
            angle = pi*i/3
            offset = (18 + 85*t**1.6) * (.8+.2*sin(i*4))
            r = (46+9*cos(i*3))*min(1., max(0., 1.35-t*1.58))
            if r > 1:
                _cloud(p, offset*cos(angle), offset*sin(angle)-40*t, r, 15*t+7*sin(i*3))
        p.restore()
    p.restore()


def _shadow(p, t):
    p.save()
    draw_clip(p, "rush", t, -240, -134, 480, 268, .55*max(0., 1-t*1.8))
    p.translate(0, 77)
    p.scale(1., min(1., t*4.5))
    draw_particle(p, "blackSmoke10", 0, -20*t, 310, 88+42*t, .87, -4)
    draw_particle(p, "twirl_03", 0, 0, 296, 66, .95)
    p.setBrush(QColor("#131125"))
    p.setPen(QPen(QColor("#a697cf"), 2.4))
    p.drawEllipse(QPointF(), 91, 16)
    sway = 16*sin(t*10)
    arm = QPainterPath(QPointF(-34, 5))
    arm.cubicTo(-120, -32, 64+sway, -79, 39, -88)
    arm.cubicTo(23, -101, -90, -136, -5, -156)
    arm.cubicTo(-57, -136, 45, -111, 64, -91)
    arm.cubicTo(83+sway, -69, -52, -33, 38, 5)
    p.drawPath(arm)
    if t > .22:
        r = 46*min(1., (t-.22)*8)
        draw_particle(p, "blackSmoke10", 0, -155, r*4, r*1.1, .72)
        draw_particle(p, "dirt_02", 0, -155, r*3.9, r*.85)
        p.drawEllipse(QPointF(0, -155), r, r*.18)
    p.restore()


def paint_seal(p, technique, center, radius, t):
    """All timings use elapsed wall time. A slow preview cannot stretch a cast."""
    p.save()
    p.translate(center)
    scale = radius / 100 * (1 - (1-min(1., t*6))**3)
    p.scale(scale, scale)
    if technique == QUICK["combo_horse"]:
        _firewall(p, t)
    elif technique == QUICK["combo_tiger"]:
        _fireball(p, t)
    elif technique == "火遁 · 龙火之术":
        _dragon_fire(p, t)
    elif technique == QUICK["combo_monkey"]:
        _lightning(p, t)
    elif technique in (QUICK["combo_cross"], QUICK["combo_ram"]):
        _smoke(p, t, technique == QUICK["combo_ram"])
    elif technique == QUICK["combo_rat"]:
        _shadow(p, t)
    else:
        _glow(p, 84, "#22b7ff", 211)
        _glow(p, 43, "#ffffff", 240)
        _streaks(p, t, "#e1faff", 9, 20)
    p.restore()
