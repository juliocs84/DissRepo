#pragma once
// Gerado por 05b_exportar_firmware_v5.ipynb (sessões sintéticas) — não editar
#include <stdint.h>

// Camada de fusão treinada (notebook 11): z = x W + b; classe = argmax(softmax(z)).
// x = [p_LSTM(Normal, Atenção, Crítico, Falha), média de 10 janelas de p_CNN(nível 0, 1, 2, 3)]; W[i][j] = FUSAO_W[i * 4 + j].
const int FUSAO_ENTRADAS = 8, FUSAO_CLASSES = 4;
const float FUSAO_W[32] = {
  2.73898864f, 0.328051835f, 0.125004008f, -5.66244173f,
  -3.07547688f, 3.38746548f, 1.0622524f, -8.82881927f,
  -77.9955292f, -5.66905069f, 1.45861137f, 4.58605576f,
  -22.440176f, -98.1070633f, -3.00631166f, 7.3349514f,
  5.90548754f, 2.15657306f, -0.981002986f, -9.30053711f,
  1.8936255f, 3.99018121f, -1.45648634f, -6.54116297f,
  -13.7237844f, -3.00149298f, 3.24384189f, 2.76363277f,
  -20.4039421f, -11.2920923f, -5.37040806f, 10.6584864f
};
const float FUSAO_B[4] = {
  -0.895949244f, 0.00582824228f, 0.42218703f, 0.688125551f
};
