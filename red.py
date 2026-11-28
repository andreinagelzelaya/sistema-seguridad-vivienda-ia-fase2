"""
============================================================
ROSTRONET - la red neuronal propia del proyecto
============================================================
Red convolucional residual, definida capa por capa en este archivo y
entrenada desde cero (sin pesos preentrenados).

Entrada : imagen de un rostro, 3 x 112 x 112, valores en [-1, 1].
Salida  : vector de 512 numeros que describe ese rostro.

Dos fotos de la misma persona dan vectores parecidos; dos personas
distintas dan vectores alejados. Reconocer a alguien es comparar su
vector con los vectores guardados de las personas conocidas.

Estructura:
    tallo     conv 3x3 (3 -> 64) + BN + PReLU                112 x 112
    etapa 1   2 bloques residuales, 64 canales                56 x 56
    etapa 2   2 bloques residuales, 128 canales               28 x 28
    etapa 3   2 bloques residuales, 256 canales               14 x 14
    etapa 4   2 bloques residuales, 512 canales                7 x 7
    cabeza    BN + conv global 7x7 por canal + BN + dropout
              + lineal (512 -> 512) + BN                       vector de 512

Durante el entrenamiento se agrega CabezaMargen: una capa que clasifica
el vector entre las miles de identidades de la base de datos y exige un
margen entre ellas. Esa capa se descarta al terminar; solo queda la red.
============================================================
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class BloqueResidual(nn.Module):
    """BN -> conv 3x3 -> BN -> PReLU -> conv 3x3 (con paso) -> BN, mas el atajo."""

    def __init__(self, entrada, salida, paso):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(entrada)
        self.conv1 = nn.Conv2d(entrada, salida, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(salida)
        self.act = nn.PReLU(salida)
        self.conv2 = nn.Conv2d(salida, salida, 3, paso, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(salida)
        if paso != 1 or entrada != salida:
            self.atajo = nn.Sequential(nn.Conv2d(entrada, salida, 1, paso, bias=False),
                                       nn.BatchNorm2d(salida))
        else:
            self.atajo = nn.Identity()

    def forward(self, x):
        y = self.conv1(self.bn1(x))
        y = self.conv2(self.act(self.bn2(y)))
        return self.bn3(y) + self.atajo(x)


class RostroNet(nn.Module):
    def __init__(self, dim=512, canales=(64, 128, 256, 512), bloques=(2, 2, 2, 2), dropout=0.2):
        super().__init__()
        self.tallo = nn.Sequential(nn.Conv2d(3, canales[0], 3, 1, 1, bias=False),
                                   nn.BatchNorm2d(canales[0]), nn.PReLU(canales[0]))
        capas, entrada = [], canales[0]
        for c, n in zip(canales, bloques):
            for i in range(n):
                capas.append(BloqueResidual(entrada, c, 2 if i == 0 else 1))
                entrada = c
        self.etapas = nn.Sequential(*capas)
        self.bn = nn.BatchNorm2d(entrada)
        # Convolucion global por canal: un filtro 7x7 por cada canal reduce el mapa
        # 7x7 a un solo numero, aprendiendo que zonas del rostro pesan mas. Usa muchos
        # menos parametros que aplanar las 7x7x512 = 25 088 salidas a una capa densa.
        self.global_canal = nn.Conv2d(entrada, entrada, 7, groups=entrada, bias=False)   # 112 / 2^4 = 7
        self.bn_global = nn.BatchNorm2d(entrada)
        self.dropout = nn.Dropout(dropout)
        self.lineal = nn.Linear(entrada, dim)
        self.bn_vector = nn.BatchNorm1d(dim)
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.etapas(self.tallo(x))
        x = self.bn_global(self.global_canal(self.bn(x))).flatten(1)
        return self.bn_vector(self.lineal(self.dropout(x)))


class CabezaMargen(nn.Module):
    """Clasificador con margen en el coseno (CosFace, Wang et al., 2018).

    Cada identidad tiene un vector 'centro'. La salida es el coseno entre el vector
    del rostro y cada centro, multiplicado por una escala s. A la identidad correcta
    se le resta un margen m: la red debe acertar con holgura, lo que junta los
    rostros de una misma persona y separa los de personas distintas."""

    def __init__(self, dim, identidades, s=32.0, m=0.35):
        super().__init__()
        self.s, self.m = s, m
        self.centros = nn.Parameter(torch.empty(identidades, dim))
        nn.init.normal_(self.centros, std=0.01)

    def forward(self, vectores, etiquetas):
        cos = F.linear(F.normalize(vectores.float()), F.normalize(self.centros))
        margen = torch.zeros_like(cos).scatter_(1, etiquetas.view(-1, 1), self.m)
        return self.s * (cos - margen)


def contar_parametros(modelo):
    return sum(p.numel() for p in modelo.parameters())


if __name__ == "__main__":
    red = RostroNet().eval()
    print(red)
    print(f"\nParametros: {contar_parametros(red):,}")
    print("Salida:", tuple(red(torch.zeros(2, 3, 112, 112)).shape))
    assert math.isclose(112 / 2 ** 4, 7)
