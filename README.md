# Restaurador de fotos con IA (prototipo)

## Ejecutar en Google Colab (recomendado, GPU gratis)

1. Runtime > Change runtime type > GPU.
2. Sube `app.py` y `requirements.txt`.
3. En una celda:

```
!pip install -r requirements.txt
!python app.py
```

Para obtener un enlace público, cambia la última línea de `app.py` a `demo.launch(share=True)`.

## Ejecutar en local

```
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python app.py
```

Abre http://127.0.0.1:7860. Sin GPU funciona, pero es lento.

## Problemas conocidos

- Error `No module named 'torchvision.transforms.functional_tensor'`: basicsr usa
  una ruta antigua de torchvision. Solución: editar `degradations.py` dentro de
  basicsr y cambiar `functional_tensor` por `functional`, o usar torchvision < 0.17.
- Los pesos de los modelos se descargan solos la primera vez que usas cada herramienta.

## Siguientes pasos

- Añadir colorización y reducción de ruido como pestañas nuevas.
- Mover el procesamiento a una API (FastAPI) con GPU en la nube.
- Guardar historial de ediciones para deshacer y rehacer.

## Licencias

Revisa la licencia de cada modelo antes de usarlo comercialmente.
