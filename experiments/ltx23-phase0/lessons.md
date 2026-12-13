# Lecciones Técnicas — LTX-2.3 LoRA Training & Dual-Mode UX

## 1. Despliegue y Sistema Operativo
- **GLIBC 2.38+ obligatorio para `ai-toolkit/ui`:** El binario precompilado de `sqlite3@^6.0.1` requiere `GLIBC_2.38`. Ubuntu 22.04 (`GLIBC_2.35`) falla en runtime; **Ubuntu 24.04 (`GLIBC_2.39`)** o la imagen preconstruida `ostris/aitoolkit:latest` resuelven el problema de raíz.
- **Fast-path con imagen preconstruida (`--image ostris/aitoolkit:latest`):** Arranca en ~60s frente a compilar/instalar dependencias desde cero en cada pod.
- **Cola de GPU en AI-Toolkit UI:** Crear/iniciar un job vía API lo deja en `queued` si la cola de GPU #0 (`is_running: false`) no se ha iniciado explícitamente desde la UI (**Start Queue**).

## 2. Optimización de VRAM y Parámetros (LTX-2.3 22B en L40S 48 GB)
- **Causa real del OOM en 44.39 GiB VRAM (`gemma3.lm_head`):** Durante `cache_text_embeddings`, `ai-toolkit` mantiene cargados en VRAM **a la vez** el Transformer 22B (`float8`) y el Text Encoder Gemma-3 12B (`float8`), superando los 44.39 GiB (+1.88 GiB al dequantizar `lm_head`) incluso con `num_frames: 41`.
- **Solución obligatoria en 48 GB:** Activar **`layer_offloading: true`** en `model` (aprovechando los >= 90 GB de RAM del sistema) junto con `low_vram: true`, `qtype: float8`, `cache_text_embeddings: true`, `cache_latents_to_disk: true` y `disable_sampling: true`.
- **Ventana temporal (`num_frames`):** Usar `num_frames: 41` (`8N+1`, ~1.7s a `24 fps`) mantiene el framerate real sin recortar los clips originales en disco.

## 3. Arquitectura Dual (UX Local / CPU vs GPU Efímero)
- **Separar UX de Cómputo (`Dockerfile.ux-local` + `init_studio.py`):**
  - El contenedor local de UX solo necesita **~400 MB** (`python:3.11-slim` + Node.js 20 + `openssh-client` + `zstd`), sin CUDA ni PyTorch.
  - **Cero coste idle de GPU** mientras se preparan datasets, captions, storyboards o se revisan keyframes.
  - **Persistencia en host (`~/ComfyFactory:/data/comfyfactory`):** Datasets, LoRAs (`.safetensors`) y renders sobreviven a reinicios del contenedor y pueden ser consumidos directamente por **Director UX**.
  - **Patrón según carga:** *Batch* (comprimir -> entrenar -> `--collect-and-stop`) para LoRA training; *Serverless* o *Session Pod* para clics interactivos de Director UX.

## 4. Portabilidad de Anotaciones
- Guardar las anotaciones de dataset en un JSON simple `{ "nombre_archivo": "caption" }` (`leinad_with_sound_captions.json`) leyendo solo los `.txt` remotos evita descargar gigabytes de vídeo y permite recargar captions al instante.

## 5. Inferencia Híbrida FLUX + LTX-2.3 y Pause-and-Pivot
- **Bug de frames negros en `.mkv` FFV1 (`LTXVTiledVAEDecode` `float16` -> `uint16` overflow):** `LTXVTiledVAEDecode` con `"working_dtype": "float16"` produce un tensor `float16` cuyo máximo finito es `65504`. Al pasar a `VHS_VideoCombine` en formato `video/ffv1-mkv` sin `pix_fmt` explícito, VHS selecciona `rgba64le` (16 bits) y multiplica `* 65535 + 0.5` en `float16`, provocando overflow a `NaN` y dejando todos los píxeles del `.mkv` en `0` (negro), aunque el preview H.264 `.mp4` de 8 bits (`* 255`) salga correcto. **Solución:** fijar `"working_dtype": "float32"` en Node `35` de `workflows/ltx23_video_from_keyframes_pipeline.json` (verificado sin warnings de overflow en `branch_pivot_91d780_master.mkv`).
- **Strengths `0.95 / 0.85` en `LTXVImgToVideoConditionOnly` para Pivot directo en Frame K:** Reducir la fuerza del ancla I2V de `1.0 / 1.0` a `0.95` (Stage 1) y `0.85` (Stage 2) permite que **Direct Step 2 (`mode="pivot"`)** introduzca nuevos elementos desde texto (como una mariposa volando y el actor girando la cabeza a partir del Frame 26) sin sobre-anclar la escena ni requerir inpainting previo (**Step 1**) cuando `Frame K` ya es limpio.
- **Poda de nodos inactivos en `wan22_frame_repair`:** Al reparar un frame con `repair_engine="kontext"` (o `"fill"`), `shot_director.py` debe eliminar del grafo los nodos `UNETLoader`/`LoraLoader` del motor no elegido (`12`/`13` para Fill o `10`/`11` para Kontext) para evitar errores de validación en `/prompt` si `flux1-fill-dev-fp8.safetensors` no está cacheado en el pod.
- **Validación Engine ↔ LoRA por cabecera `.safetensors` (`lora_compat.py`):** Inspeccionar solo el JSON inicial de `.safetensors` (sin cargar tensores en RAM) permite clasificar instantáneamente cada LoRA (`ltx23`, `wan22`, `flux`), bloquear cruces en `/api/cast_config` (`HTTP 400`) y `ShotDirector`, y deshabilitar LoRAs incompatibles en el selector de **1. StudioMode**.
- **Separación de Motion, Diálogo (`spoken_text`) y Audio Cue (`audio_cue`) + `master_portrait.png`:** Todo `Master Portrait Kontext` vive en `outputs/<proyecto>/characters/<char_id>/master_portrait.png`, y el Render Gate (`Section 4`) adapta título/badge y toggle **Fast Distill** (`LTX-2.3` `8-step` vs `25-step dev`; `Wan 2.2` `4-step LightX2V` vs `24-step MoE`) manteniendo `spoken_text` y `audio_cue` separados de `video_motion_prompt`.
