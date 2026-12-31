"""Silent, deterministic camera overlays in hand-centred coordinates."""

from math import cos, pi, sin, tau

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainterPath, QPen, QRadialGradient

ICE = "#74eeff"
PINK = "#ff78bc"
GOLD = "#ffde78"
WHITE = "#fffcf3"


def _halo(p, x, y, r, tint, opacity):
    color = QColor(tint)
    color.setAlphaF(opacity)
    light = QRadialGradient(x, y, r)
    light.setColorAt(0, color)
    color.setAlpha(0)
    light.setColorAt(1, color)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(light)
    p.drawEllipse(QPointF(x, y), r, r)


def _star(p, x, y, r, color):
    path = QPainterPath(QPointF(x, y-r))
    path.quadTo(x, y, x+r*.78, y)
    path.quadTo(x, y, x, y+r)
    path.quadTo(x, y, x-r*.78, y)
    path.quadTo(x, y, x, y-r)
    p.fillPath(path, QColor(color))


def _fireworks(p, t):
    for x, y, delay, tint in ((-89, 1, 0., PINK), (85, -16, .13, ICE), (3, -47, .28, GOLD)):
        u = (t-delay)/.71
        if not 0 < u < 1:
            continue
        p.save()
        p.translate(x, y+73*u*u)
        p.setOpacity(p.opacity()*(1-u*u))
        _halo(p, 0, 0, 100, tint, .8*(1-u)**2)
        _star(p, 0, 0, 25*(1-u), WHITE)
        for i in range(22):
            a = i*tau/22
            d = (77+13*sin(i*5))*(1-(1-u)**3)
            tail = d*(.44+.44*u)
            end = QPointF(cos(a)*d, sin(a)*d)
            p.setPen(QPen(QColor(tint if i%3 else WHITE), 3.6-1.7*u))
            p.drawLine(QPointF(cos(a)*tail, sin(a)*tail), end)
            _star(p, end.x(), end.y(), 7.7-4*u, WHITE)
            if i%2 == 0:
                _star(p, cos(a+.14)*d*.57, sin(a+.14)*d*.57, 6, tint)
        p.restore()


def _beat(p, t):
    pulse = .5+.5*cos(t*tau*4)
    _halo(p, 0, 0, 115, "#9554ff", .68)
    for i in range(-18, 19):
        x = i*9
        h = (1-abs(i)/20)*(25+19*sin(abs(i)*.68-t*22)+21*pulse)+3
        shade = QColor.fromHsvF(.50+.4*(i+18)/36, .72, 1.)
        p.setPen(QPen(shade, 4.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(QPointF(x, -h), QPointF(x, h))
    p.scale(1+pulse*.15, 1+pulse*.15)
    bolt = QPainterPath(QPointF(15, -75))
    for xy in ((-43, 12), (-10, 12), (-21, 73), (44, -17), (10, -17)):
        bolt.lineTo(*xy)
    bolt.closeSubpath()
    p.strokePath(bolt, QPen(QColor("#281753"), 12))
    p.strokePath(bolt, QPen(QColor(GOLD), 5))
    p.fillPath(bolt, QColor(WHITE))


def _blossom(p, t):
    _halo(p, 0, 0, 91, PINK, .58)
    petal = QPainterPath(QPointF())
    petal.cubicTo(-12, -10, -19, -30, -5, -33)
    petal.lineTo(0, -27)
    petal.lineTo(5, -33)
    petal.cubicTo(19, -30, 12, -10, 0, 0)
    for i in range(25):
        u = (t+i*.618)%1
        p.save()
        p.translate((i%9-4)*37 + 28*sin(5*u+i), -125+253*u)
        p.rotate(320*u+i*54)
        p.scale(.35*cos(u*6+i), .26+.2*(i%4)/3)
        p.fillPath(petal, QColor(("#ff95b9", "#fff3fa", "#ffbedb")[i%3]))
        p.restore()
    grad = QLinearGradient(0, 0, 0, -32)
    grad.setColorAt(0, QColor("#fa478b"))
    grad.setColorAt(1, QColor("#fff2f7"))
    p.rotate(64*t)
    p.scale(1.55, 1.55)
    for _ in range(5):
        p.rotate(72)
        p.fillPath(petal, grad)
        p.strokePath(petal, QPen(QColor(WHITE), 1.))
        _star(p, 0, -8, 4, GOLD)


def _planet(p, t):
    p.rotate(-18+6*sin(t*4))
    _halo(p, 0, 0, 125, "#586dff", .8)
    ring = QRectF(-111, -23, 222, 46)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(QColor("#ffba6c"), 7))
    p.drawEllipse(ring)
    surface = QRadialGradient(-22, -28, 98)
    for at, color in ((0., "#faf5be"), (.31, "#fc978d"), (.63, "#a54cc2"), (1., "#22134e")):
        surface.setColorAt(at, QColor(color))
    p.setBrush(surface)
    p.setPen(QPen(QColor("#ffe1cb"), 1.6))
    p.drawEllipse(QPointF(), 59, 59)
    for w, shade in ((10, "#642750"), (6, GOLD), (2, WHITE)):
        p.setPen(QPen(QColor(shade), w))
        p.drawArc(ring, 180*16, 180*16)
    x, y = 111*cos(t*tau), 23*sin(t*tau)
    if y >= 0 or abs(x) > 62:
        _halo(p, x, y, 28, ICE, .96)
        _star(p, x, y, 15, WHITE)
    for i in range(12):
        a = i*2.4
        _star(p, 137*cos(a), 86*sin(a), 6+4*sin(i+10*t), ICE if i%2 else GOLD)


def _rainbow(p, t):
    p.translate(0, 58)
    sweep = min(1., t*2.1)
    for i, color in enumerate(("#ff6474", "#ffac48", GOLD, "#6ceca5", ICE, "#9097ff", "#de95ff")):
        r = 136-8*i
        p.setPen(QPen(QColor(color), 8.5))
        p.drawArc(QRectF(-r, -r, 2*r, 2*r), 180*16, -int(180*16*sweep))
    p.setPen(Qt.PenStyle.NoPen)
    for u in (0., sweep):
        x, y = -112*cos(u*pi), -112*sin(u*pi)
        p.setBrush(QColor(WHITE))
        for dx, dy, radius in ((-21, 0, 15), (20, 1, 17), (0, -9, 22), (0, 1, 18)):
            p.drawEllipse(QPointF(x+dx, y+dy), radius, radius)
    for i in range(15):
        a = pi*i/14
        r = 151 if i%2 else 74
        _star(p, r*cos(a), -r*sin(a), 7+4*sin(i+12*t), WHITE)


def _meteors(p, t):
    for i in range(16):
        u = (t*1.3+i*.618)%1
        x, y = 218-436*u, ((i*7)%16-7.5)*14+165*(u-.5)
        color = QColor((PINK, GOLD, ICE, "#b792ff")[i%4])
        _halo(p, x, y, 14+i%5, color, .64)
        tail = QLinearGradient(x, y, x+104, y-40)
        tail.setColorAt(0, color)
        color.setAlpha(0)
        tail.setColorAt(1, color)
        p.setPen(QPen(tail, 2+i%4))
        p.drawLine(QPointF(x, y), QPointF(x+104, y-40))
        _star(p, x, y, 8+i%6, WHITE)


def _portal(p, t):
    _halo(p, 0, 0, 134, "#832aff", .92)
    p.setBrush(QColor("#dc14082c"))
    p.drawEllipse(QPointF(), 75, 75)
    p.setBrush(Qt.BrushStyle.NoBrush)
    for i in range(28):
        u = (i*.618+t*1.8)%1
        r = 17+93*(1-u)**2
        shade = QColor((ICE, "#b974ff", "#ff74d4", WHITE)[i%4])
        shade.setAlphaF(sin(pi*u)**.5)
        p.setPen(QPen(shade, 1+3*(1-u)))
        a = i*137+490*t+82*u + (i%3)*120
        p.drawArc(QRectF(-r, -r, 2*r, 2*r), int(a*16), 78*16)
        _star(p, r*cos(a*pi/180), -r*sin(a*pi/180), 6*(1-u), WHITE)
    _star(p, 0, 0, 11+5*sin(t*11), WHITE)


EFFECTS = {
    "egg_victory": _fireworks, "egg_rock": _beat, "egg_pinky": _blossom,
    "egg_touch": _planet, "egg_rainbow": _rainbow, "egg_meteor": _meteors,
    "egg_portal": _portal,
}


def paint_surprise(p, name, center, radius, t):
    p.save()
    p.translate(center)
    scale = radius/100 * (1 - (1-min(1., t*6))**3)
    p.scale(scale, scale)
    EFFECTS[name](p, t)
    p.restore()
