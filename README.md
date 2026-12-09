# Restaurador de fotos con IA (prototipo)

Herramientas: reparar daños con pincel (LaMa) y mejorar/ampliar x4 (Real-ESRGAN, cargado con spandrel).

## Ejecutar en Google Colab (GPU gratis)

1. Entorno de ejecución > Cambiar tipo de entorno > GPU T4.
2. En una celda:

```
%cd /content
!rm -rf restaurador-fotos
!git clone https://github.com/TU-USUARIO/restaurador-fotos
%cd restaurador-fotos
!pip install -r requirements.txt
!pip install --no-deps simple-lama-inpainting
!pip install fire
```

3. En otra celda:

```
!python app.py
```

Busca en la salida el enlace que termina en `gradio.live` y ábrelo.

## Notas

- Los pesos de los modelos se descargan solos la primera vez que usas cada herramienta.
- La imagen de entrada se reduce a 1200 px de lado mayor para no agotar la memoria.
- Si falla la instalación de LaMa, la pestaña "Mejorar y ampliar" sigue funcionando.

## Siguientes pasos

- Restauración de rostros (GFPGAN o CodeFormer) con spandrel.
- Colorización y reducción de ruido.
- Mover el procesamiento a una API con GPU en la nube.

## Licencias

Revisa la licencia de cada modelo antes de usarlo comercialmente.
