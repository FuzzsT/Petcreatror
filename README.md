# PetCreator 3D — Amberwing Studio

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FuzzsT/Petcreatror/blob/main/PetCreator-OneClick.ipynb)

**[PRYWATNE STUDIO — strona GUI](https://colab.research.google.com/github/FuzzsT/Petcreatror/blob/main/PetCreator-Studio.ipynb)** (wyłącznie uprawnione płatne Colab lub własne środowisko) · **[ONE CLICK — START + generowanie GLB](https://colab.research.google.com/github/FuzzsT/Petcreatror/blob/main/PetCreator-OneClick.ipynb)** · [Notebook Advanced / AIO](https://colab.research.google.com/github/FuzzsT/Petcreatror/blob/main/PetCreator-Colab.ipynb) · [Microsoft TRELLIS.2 demo](https://huggingface.co/spaces/microsoft/TRELLIS.2)

Image-to-3D dla Amberwinga i innych własnych postaci. Import 1–8 referencji, wybór backendu zgodnie z GPU, eksport rzeczywistej geometrii GLB. Bez zastępowania modelu grafiką SVG, animowanym atlasem ani płaskim obrazem.

## One Click — uruchomienie

1. Kliknij **Open In Colab** na górze README.
2. Wybierz **Środowisko wykonawcze → Zmień typ środowiska wykonawczego → T4 GPU** (albo dostępny mocniejszy GPU). Notebook ma zapisane metadane `accelerator: GPU` i `gpuType: T4`. Rzeczywisty przydział kontroluje Colab.
3. Uruchom jedną komórkę **START — GPU + instalacja + generowanie GLB**.
4. Wybierz obrazy. Na końcu pobierz ZIP z modelami, manifestem i raportem czasu.
5. Kolejną generację można wykonać w Advanced bez powtarzania instalacji.

**Advanced / AIO:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FuzzsT/Petcreatror/blob/main/PetCreator-Colab.ipynb)

Zaawansowany notebook rozdziela instalację, generację, pobieranie wybranego modelu oraz diagnostykę. Oba notebooki mają formularze Colab i GPU w metadanych. Nie uruchamiają automatycznie publicznego Web UI. Na bezpłatnych zarządzanych sesjach korzystaj z komórek notebooka zgodnie z [FAQ Colab](https://research.google.com/colaboratory/faq.html).

## Dwie wersje

- **[PetCreator-Studio](https://colab.research.google.com/github/FuzzsT/Petcreatror/blob/main/PetCreator-Studio.ipynb)**: osobna strona Gradio — upload 1–8 obrazów, kolejka GPU, podgląd 3D, lista kandydatów i pobieranie GLB. Zaznacz `CONFIRM_ELIGIBLE_COLAB=True` wyłącznie w uprawnionej sesji płatnej Colab z dodatnim saldem compute units lub własnym środowisku zgodnym z [FAQ Colab](https://research.google.com/colaboratory/faq.html). START uruchamia serwer na dynamicznym porcie 127.0.0.1, sprawdza lokalne HTTP i konfigurację, a adres pobiera z oficjalnego proxy kernela Colab. Bez publicznego tunelu i bez udostępniania linku. Niezaznaczone `CONFIRM_ELIGIBLE_COLAB` nie powoduje błędu kernela: START przechodzi do upload→ZIP wewnątrz notebooka, bez witryny. Jeśli prywatny proxy jest niedostępny, ponów START albo odznacz potwierdzenie. Zatrzymanie Studio następuje po zakończeniu bieżącej pracy w ostatniej komórce.
- **[PetCreator-OneClick](https://colab.research.google.com/github/FuzzsT/Petcreatror/blob/main/PetCreator-OneClick.ipynb)**: istniejący upload referencji → GLB + ZIP, bez konieczności uruchamiania strony. To domyślny bezpieczny sposób na bezpłatnej sesji Colab.
- W obu wariantach T4/L4 mogą wykorzystywać TripoSR; wymóg 24 GiB dotyczy TRELLIS.2, nie TripoSR. Jakość 256 jest trybem podglądu TripoSR po aktualizacji pamięci; starszy backend jej nie akceptuje.

## Akceleracja i profile

| Profil | Warunek | Backend | Domyślna rozdzielczość |
|---|---|---|---|
| triposr-low-vram | 6–<12 GiB wolnego VRAM | TripoSR / CUDA | 256 poniżej 10 GiB, w przeciwnym razie 512 |
| triposr-balanced | ≥12 GiB, poniżej progu TRELLIS.2 lub starsza architektura | TripoSR / CUDA | 512 |
| trellis-quality | SM80+, ≥24 GiB wolnego VRAM i ≥24 GiB całkowitego | TRELLIS.2 / CUDA | 512 lub 1024 przy ≥32 GiB wolnych |
| remote | jawne wybranie trybu i zgoda na upload | publiczny Microsoft Space | 512 |

`auto` wybiera profil lokalny po pomiarze rzeczywistej wolnej pamięci i wykonaniu operacji macierzowej na CUDA. T4 i L4 mogą wybrać TripoSR; A100/H100 mogą wybrać TRELLIS.2. Progi są konserwatywną polityką projektu, nie benchmarkiem. Nie ma cichego fallbacku na CPU lub chmurę. Brak GPU powoduje komunikat diagnostyczny. T4 nie otrzymuje FlashAttention 2 ani ustawień BF16 przeznaczonych dla nowszej architektury.

- `CUDA_MODULE_LOADING=LAZY`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, ograniczona równoległość kompilacji.
- TripoSR korzysta z izolowanego Python 3.11 (uv) i PyTorch 2.6.0 CUDA 12.4. Nie zależy od systemowego venv Python 3.13 ani kompilacji torchmcubes. Inferencja sieci i zapytania gęstości/koloru działają na CUDA; marching cubes wykonuje scikit-image na CPU, jawnie. Siatka gęstości jest budowana w porcjach na GPU i przechowywana na CPU; [szczegóły oszczędzania VRAM](docs/TRIPOSR_LOW_MEMORY.md). Stary katalog triposr-env jest pomijany.
- TRELLIS.2 używa oddzielnego środowiska Conda / Python 3.10 / PyTorch 2.6.0 CUDA 12.4 zgodnie z upstream. Wymaga dostępnego nvcc i zgodnego toolchainu. Na niekompatybilnej sesji instalacja kończy się błędem.
- Opcjonalny `CACHE_ON_DRIVE` zachowuje cache wag Hugging Face na prywatnym Dysku Google; przy błędzie montowania notebook używa dysku lokalnego. Środowiska wykonawcze są lokalne dla sesji.
- Zapis raportu GPU, CUDA, wybranego profilu i czasu generacji. Brak deklarowanego przyspieszenia procentowego bez pomiarów.
- Przypięte źródła: TripoSR `107cefdc244c39106fa830359024f6a2f1c78871`, TRELLIS.2 `75fbf0183001ed9876c8dbb35de6b68552ee08bd`. Wagi i część zależności upstream nie są kopiowane do repo.

## Hotfix Colab — Python 3.13 / Tesla T4

Jeżeli poprzedni START zakończył się `CalledProcessError: python3 -m venv`, otwórz ponownie aktualny One Click z GitHub, zrestartuj środowisko wykonawcze i pozostaw BACKEND=auto lub triposr. Instalator uv tworzy nowy katalog triposr-py311-cu124-v2, więc nie korzysta z niedokończonego starego środowiska. Testuje CUDA i marching cubes wewnątrz tego samego interpretera, który ma generować model. Nie obniża systemowej wersji Python ani Torch Colab. Pełny przebieg na Tesla T4 wymaga weryfikacji na GPU; nie jest potwierdzony przez zwykły CI.

## Hotfix zależności TripoSR

Transformers 4.35.0 wymagał Tokenizers 0.14.x, który nie dopuszczał Hugging Face Hub >=0.25. Instalacja była więc nierozwiązywalna. Teraz używamy Transformers 4.36.2, Tokenizers 0.15.2 i Hub 0.36.0. Instalator ponownie wykorzystuje lokalne środowisko Python 3.11, sprawdza jego pakiety przez `uv pip check` i wykonuje sondę CUDA przed zapisaniem znacznika zależności. Przy błędzie pełny log pozostaje w `/content/petcreator-runtime/logs/triposr-dependencies.log`. CI weryfikuje prawdziwy resolver PyPI dla Pythona 3.11, ale nie generuje modeli na GPU.

## Ustawienia generowania

| Parametr | Znaczenie |
|---|---|
| BACKEND | auto, triposr, trellis-local, trellis-space |
| QUALITY | auto / 256 (podgląd TripoSR po aktualizacji pamięci) / 512 / 1024 / 1536; TripoSR mapuje jakość na rozdzielczość marching cubes |
| SEED, FACES, TEXTURE, STEPS | Parametry TRELLIS.2; nie wpływają na obecny eksport TripoSR |
| ALLOW_REMOTE | Domyślnie false. Dopiero true wraz z trellis-space umożliwia przesłanie referencji do Microsoft Space |
| CACHE_ON_DRIVE | Domyślnie false; opcjonalny prywatny cache |
| DOWNLOAD_ZIP | Domyślnie true; zapis aktualnego przebiegu |

**Wiele referencji:** każda tworzy oddzielnego kandydata. Nie jest to wspólna rekonstrukcja wielowidokowa. Nie łączymy niespójnych siatek w jeden model. TripoSR eksportuje GLB z kolorami wierzchołków, TRELLIS.2 może eksportować materiały PBR. Model 3D wymaga dalszego riggingu; sama geometria nie oznacza gotowego szkieletu.

## Aplikacja i dalsza integracja

`app.py` udostępnia lokalny interfejs Gradio do importu obrazów, podglądu modeli i eksportu. Wymaga wcześniej skonfigurowanego backendu oraz zależności z `requirements.txt`. Uruchomienie: `python app.py --backend triposr` (środowisko z GPU). Nie publikuj adresu prywatnego serwera.

Wygenerowany GLB można otworzyć w Blenderze. Dodaj szkielet (tułów, głowa, łapy, skrzydła, ogon), wagi skinningu oraz animacje Idle/Walk/Dance/Fly. Manifest informuje, czy plik zawiera skin i animacje. Odtwarzacz Amberwinga 3D jest dostępny jako osobna wersja beta. Nie jest jeszcze zintegrowany z dotychczasowym userscriptem 1.9.1 ani jego agentami.

## Amberwing 2.0 — WebGL beta

[Źródło odtwarzacza](userscript/main.mjs) · [GitHub Actions — build](https://github.com/FuzzsT/Petcreatror/actions/workflows/colab-contract.yml)

1. Otwórz zakończony pomyślnie workflow i pobierz artefakt **Amberwing-2.0-GLB-beta**.
2. Rozpakuj i zainstaluj plik `Amberwing-2.0.user.js` w Violentmonkey. Wyłącz wcześniejszą kopię Amberwinga.
3. Kliknij PetCreator 3D, otwórz panel i wybierz własny plik GLB (do 128 MiB). Model jest odczytywany lokalnie, bez wysyłania do serwera.
4. GLB ze szkieletem i klipami Idle/Dance może odtwarzać rzeczywiste animacje. GLB bez szkieletu pokazuje nieruchomą geometrię 3D. Nie ma zastępczej grafiki 2D.
5. Opcjonalnie włącz synchronizację zegara YouTube. Między kartami zapisywany jest wyłącznie stan odtwarzania, czas i tempo, bez audio i treści strony. Model należy wczytać osobno w każdej karcie.
6. Pływające okno używa Document Picture-in-Picture, jeśli przeglądarka je obsługuje. Zgodność z równoczesnym PiP YouTube i minimalizacją wymaga testu na urządzeniu.

Build lokalny: `npm install && npm test && npm run build`. Biblioteka Three.js jest bundlowana do pliku userscriptu; nie ma importu z CDN podczas pracy. Zewnętrzne zasoby GLB i niewspierane formaty kompresji są odrzucane. Beta nie tworzy automatycznie riggu, nie generuje choreografii kości bez klipu Dance i nie zawiera gotowego modelu Amberwing.

## Struktura

```text
PetCreator-OneClick.ipynb   # jeden START, metadane T4
PetCreator-Studio.ipynb     # osobne prywatne GUI dla uprawnionej sesji
colab_ui.py                # oficjalny proxy Colab i loopback ASGI
PetCreator-Colab.ipynb      # AIO, metadane T4
accelerator.py              # CUDA probe i profile
colab_setup.py              # instalacja i izolowane środowiska
core.py                     # batch, walidacja GLB, manifest
trellis_worker.py           # lokalny worker TRELLIS.2
triposr_worker.py           # CUDA inference, CPU surface extraction
requirements-triposr.txt    # izolowane zależności
app.py                      # Gradio
requirements.txt
tests/test_colab_contract.py
userscript/main.mjs         # renderer WebGL
userscript/logic.mjs        # walidacja GLB i zegar muzyki
userscript/build.mjs        # bundlowanie offline
package.json
tests/viewer.test.mjs
```

## Walidacja i ograniczenia

`python -m unittest discover -s tests -v` sprawdza metadane, linki, składnię kodu notebooków i profile GPU bez pobierania modeli. Testy kontraktowe nie zastępują rzeczywistego uruchomienia Colab. Pełnej instalacji CUDA i generacji na GPU nie zweryfikowano jeszcze w tej rewizji. Publiczny Space może mieć limity, kolejkę lub zmienić API; tryb zdalny jest eksperymentalny.

## Upstream

[TripoSR](https://github.com/VAST-AI-Research/TripoSR) · [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) · [TRELLIS.2 weights](https://huggingface.co/microsoft/TRELLIS.2-4B). Obowiązują licencje odpowiednich kodów i wag. Projekt nie dystrybuuje modeli ani płatnych kluczy API.

## Dance Rig — rzeczywisty szkielet i animacje kończyn (CPU)

**[PetCreator-DanceRig — Open in Colab](https://colab.research.google.com/github/FuzzsT/Petcreatror/blob/main/PetCreator-DanceRig.ipynb)** — odrębny notebook z oficjalnym Blender Foundation `bpy==4.5.3` w izolowanym Pythonie 3.11. Nie używa GPU, nie wymaga 24 GiB VRAM, nie przesyła GLB do zewnętrznych usług. Importuje jeden statyczny GLB w neutralnej pionowej A/T-pose z odsuniętymi łapami i rozdzielonymi nogami; odrzuca modele ze szkieletem, istniejącymi animacjami, niepasującymi proporcjami lub zewnętrznymi zasobami.

Regulowane punkty szablonu obejmują miednicę, barki, kolana, łapy i szyję. Zachowuje powierzchnię, UV i kolory wierzchołków bez remeshu, nadając deterministyczne przybliżone wagi do 4 kości na wierzchołek. Nie jest to automatyczny AI rig; skrzydła/ogon nie są osobno artykułowane, a model może wymagać poprawek wag w Blenderze. `FRONT` wybiera przód w Blender Z-up (import GLB konwertuje Y-up), `BACK_PLATE` ogranicza deformowanie tylnych skrzydeł przez łapy. Oryginał pozostaje niezmieniony. Wynik zawiera skin i 7 oryginalnych klipów Idle, Slender, Glowstick, Chill, Groove, Energy, Air — osobne rotacje łokci, kolan, barków, bioder i tułowia, bez przesuwania całej postaci w bok. Walidator odczytuje rzeczywiste accessory glTF i wymaga niezależnych rotacji stawów, nie ruchu korzenia, skali czy morfu.

To nie zastępuje AI riggingu na złożonych pozach; np. [UniRig](https://github.com/VAST-AI-Research/UniRig) jest odrębnym projektem, którego zależności i GPU trzeba sprawdzić przed instalacją. Pełnej rekonstrukcji riggu z samego obrazu ani poprawności wizualnej dla każdego GLB nie gwarantujemy. Test `rig-smoke.yml` uruchamia rzeczywiste Blender CPU na syntetycznej postaci i sprawdza eksport, kolory oraz klipy.

## MultiView — jeden wspólny model, nie osobni kandydaci

**[PetCreator-MultiView — Open in Colab](https://colab.research.google.com/github/FuzzsT/Petcreatror/blob/main/PetCreator-MultiView.ipynb)** — odrębna eksperymentalna rekonstrukcja kilku widoków jednej niezmiennej postaci. Zamiast osobnych siatek TripoSR przekazuje 4/6 rzeczywistych, uporządkowanych obrazów i odpowiadające im kamery do jednego oficjalnego etapu InstantMesh NeRF-base. Nie generuje obrazów dyfuzją i nie przesyła referencji do zdalnego modelu. Nie skleja siatek.

**Ważne:** wymagane są kalibrowane widoki dokładnie tej samej neutralnej A/T-pose: azymuty 30,90,150,210,270,330 oraz elewacje +20,-10,+20,-10,+20,-10, promień 4/FOV30, środek na postaci i białe/tło przezroczyste. Nazwy `view01.png`…`view06.png`, dla czterech widoków sloty 1,3,5,6. Różne pozy z ilustracji lub przycięcia nie spełniają kontraktu. Notebook sprawdza kolejność, format i duplikaty, ale użytkownik musi potwierdzić rzeczywiste parametry kamer i niezmienną pozę; nie ma automatycznego wykrywania pozy. Dokładna tabela jest w notebooku.

T4/L4 z >=8 GiB wolnego VRAM to konserwatywny próg eksperymentalny, nie pomiar. Izolowany Python3.11/Torch2.6 CUDA12.4, model 1.25 GB z weryfikacją SHA256, wyłącznie bezpieczne ładowanie wag. Wspólny latent na GPU, ograniczone porcje zapytań gęstości/koloru i marching cubes na CPU. Rozdzielczości 128/192/256. Wynik jeden GLB z kolorami wierzchołków, bez gotowej do VRChat tekstury UV, retopologii i szkieletu; jakość zależy od zgodności widoków. Po sprawdzeniu neutralnej geometrii można użyć DanceRig, a końcową jakość dopracować w Blenderze. CI testuje prawdziwy przypięty kod upstream na miniaturowym modelu CPU, nie pełne wagi na T4.

[InstantMesh code](https://github.com/TencentARC/InstantMesh) i [model card](https://huggingface.co/TencentARC/InstantMesh) (Apache-2.0); niektóre pliki renderer upstream mają osobne oznaczenia NVIDIA, sprawdź ich warunki przed redystrybucją/użyciem komercyjnym. Nie kopiujemy kodu renderer ani wag do repozytorium.

## Avatar AIO — one continuous workflow

[Open PetCreator-Avatar-AIO in Colab](https://colab.research.google.com/github/FuzzsT/Petcreatror/blob/main/PetCreator-Avatar-AIO.ipynb)

Upload 1–8 JPG/PNG/WebP/TIFF/WebM files or one existing static GLB. Select the workflow: single-reference (choose one neutral source if several differing poses), calibrated-multiview (exact camera slots above; one shared neutral pose), or existing-glb. WebM uses the chosen time in seconds and TIFF the chosen zero-based page. Preview selected frames and explicitly confirm pose/calibration before inference. Frame/page choices apply to all uploaded files of that format. Local TripoSR uses the available GPU; multiview uses its separate pinned environment and requires estimated 8 GiB free. No external inference or upload.

The generated static GLB is passed directly to the CPU template rig; no hand transfers. Successful ZIP includes static source, validated skeletal GLB, editable Blender scene, validated clip report, log and target report. VRChat-prep also exports FBX for manual import; VTuber-prep **does not claim native VRM support**. Facial blendshapes, humanoid mapping, texture/retopology corrections, VRM or Unity/VRChat validation are required before publishing. Amberwing target supplies the model/animation data, not a Windows host. Source geometry, pose and camera quality limit the result. If rigging fails the static mesh is retained and a full child stdout/stderr log is displayed and downloadable. The existing DanceRig notebook now has the same diagnostic behavior.

### Automatic source selection

Avatar AIO defaults to `REFERENCE_SELECTION=auto-strict`. A batch such as `01-neutral-standing.png`, `02-sitting.png`, `03-wave.png`, `04-walk.png`, `05-flight-wings-up.png`, `06-flight-wings-open.png`, `07-stretch.png` automatically selects `01-neutral-standing.png` and starts without the reference number/YES prompts. The selection uses filename labels and a simple foreground/framing score, not AI pose detection. Contradictory/action labels and blank foreground are excluded. If no confidently labelled neutral candidate is found, the notebook requests selection/confirmation. `auto-best` explicitly permits a weaker single-reference choice; `manual` restores selection. Other uploaded pose names are recorded as motion concepts in the report only, not treated as actual motion captures or additional geometry. Real 4/6 view reconstruction remains an explicit separate calibrated mode. The CPU rig can still reject geometrically unsuitable inputs, with full diagnostic logs.

### Color, detail and motion pack

New TripoSR exports decode the renderer's display-coded RGB to linear glTF vertex COLOR_0 once and set an explicit matte nonmetallic PBR material. Existing imported GLB colors are preserved unchanged. This corrects a potential washed-out appearance, but lighting and model predictions can still differ from the original drawing. Default Avatar AIO asks for 1024 quality (384³ TripoSR grid, memory-capped) and 256³ calibrated multiview grid. Higher grids cost time/RAM and cannot invent source detail. Use a crisp full-body neutral transparent reference and separated arms/legs. For stronger reconstruction use calibrated images of one pose rather than separate action drawings.

The rig includes 18 original clips: Idle, Slender, Glowstick, Chill, Groove, Energy, Air, Wave, Jump, Fly, Glide, Walk, Run, Sit, Sleep, Stretch, Play, Sniff. Jump includes actual bone-local hips height as well as leg tuck, so the viewer should not add another vertical jump to the same clip. Fly/Glide articulate body limbs; true independent flapping needs separately named and spatially checked `Wing.L` / `Wing.R` mesh objects; optional `Tail` is analogous. Single fused neural meshes are not automatically segmented and their wings/tail may remain fixed. Sit/Sleep are already posed looping actions (the viewer can crossfade in/out). These are template motions, not professional motion capture or an automatic VRChat/VTuber validation.

References: [official TripoSR export implementation](https://github.com/VAST-AI-Research/TripoSR/blob/main/run.py) and [glTF vertex-color semantics](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html).
