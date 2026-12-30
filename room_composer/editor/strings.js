const en = {
    title: "Room Editor", undo: "Undo", redo: "Redo", photoView: "Back to photo", save: "Save", saving: "Saving…", cancel: "Cancel",
    maximize: "Maximize window", restore: "Restore window",
    move: "Move (W)", rotate: "Rotate (E)", resize: "Resize (R)", measure: "Measure the room (M)", grid: "Floor grid (G)", snap: "Snap to steps (S, or hold Shift)",
    objects: "Objects", import: "Import", importModel: "Import 3D model", noObjects: "GLB, OBJ, FBX, STL and other 3D formats. You can also drop the files on the photo.",
    object: "Object", show: "Show", hide: "Hide", duplicate: "Duplicate", remove: "Delete", rename: "Double-click to rename", loadingModel: "Loading model…",
    width: "Width", height: "Height", depth: "Depth", linked: "Keep proportions", unlinked: "Change one side at a time",
    parts: "Parts", allParts: "All parts", part: "Part", partsCount: "{count} parts",
    materials: "Materials", search: "Search materials", allCategories: "All", addMaterial: "Add your own image", addColor: "Add a solid color", noResults: "No material with this name.",
    connectHint: "Drag a material onto a part of the object.", materialAdded: "Added to your materials. Drag it onto a part of the object.",
    editMaterial: "Rename or remove", materialName: "Name of the material", forget: "Remove from your materials", worn: "This scene is using it",
    wholeHint: "Shift: the whole object", nodeHint: "Drag to connect another part. Backspace removes it.", endHint: "Drag to move or disconnect",
    releaseToDisconnect: "Release to disconnect", disconnect: "Disconnect",
    scale: "Scale", rotation: "Rotation", turn: "By axis", turnHint: "Turns only the sides that face this axis. Drag sideways; hold Shift for steps of 15°.",
    shift: "Offset (cm)", shiftHint: "Moves the texture along this axis. Drag sideways; hold Shift for steps of 5 cm.",
    blend: "Blending", blendHint: "How softly the sides of the texture meet", reset: "Reset the settings of the texture", color: "Color",
    createRoom: "Create 3D room", roomIntro: "MoGe turns this photo into a 3D room, where your objects take their real place and size.",
    opening: "Opening the photo…", saveNeedsRoom: "Create the 3D room first", "lost-room": "The 3D room of this scene is no longer in ComfyUI/output. Create it again: the objects keep their place.",
    waitingQueue: "Waiting for the ComfyUI queue…", readingPhoto: "Reading the photo…", loadingMoge: "Loading MoGe…",
    buildingRoom: "Building the 3D room…", loadingRoom: "Loading the 3D room…", uploading: "Uploading…",
    measureHint: "Click the two ends of something you know the length of, such as a door.", measureLength: "Real length", removeMeasure: "Remove this measure",
    dragHint: "Drag to look around, scroll to zoom. The saved image always uses the point of view of the photo.",
    "error-model": "This 3D model cannot be read: {name}", "error-material": "The image of this material cannot be read: {name}",
    "error-photo": "The photo cannot be opened. Check the room image selected in the node.", "error-editor": "The editor cannot start: {message}",
    "error-room": "The 3D room could not be created: {message}", "error-save": "The scene could not be saved: {message}",
    "unsupported-files": "No 3D model among these files. Use GLB, GLTF, OBJ, FBX, STL, PLY, DAE, 3DS, 3MF, AMF, USD or VRML.",
    "unreadable-image": "This image cannot be read. Use a JPG, PNG or WebP file.", "too-large": "This file is larger than ComfyUI accepts. Start ComfyUI with a higher --max-upload-size.",
    upload: "ComfyUI did not accept the file.", queue: "ComfyUI did not accept the job.", room: "MoGe did not return a room.",
    "no-moge-nodes": "this ComfyUI has no MoGe nodes. Update ComfyUI.", "no-moge-model": "no MoGe model is installed. Put moge_2_vitl_normal_fp16.safetensors in models/geometry_estimation.",
    "missing-model": "the model {name} cannot be read. Import it again, or delete it and save.",
    "too-many": "The scene has {count} different materials, and the node has room for {max}. Use fewer materials.",
};

const it = {
    title: "Editor stanza", undo: "Annulla modifica", redo: "Ripristina", photoView: "Torna alla foto", save: "Salva", saving: "Salvataggio…", cancel: "Annulla",
    maximize: "Massimizza finestra", restore: "Ripristina finestra",
    move: "Sposta (W)", rotate: "Ruota (E)", resize: "Ridimensiona (R)", measure: "Misura la stanza (M)", grid: "Griglia sul pavimento (G)", snap: "Aggancia a passi regolari (S, o tieni premuto Maiusc)",
    objects: "Oggetti", import: "Importa", importModel: "Importa modello 3D", noObjects: "GLB, OBJ, FBX, STL e altri formati 3D. Puoi anche trascinare i file sulla foto.",
    object: "Oggetto", show: "Mostra", hide: "Nascondi", duplicate: "Duplica", remove: "Elimina", rename: "Doppio clic per rinominare", loadingModel: "Carico il modello…",
    width: "Larghezza", height: "Altezza", depth: "Profondità", linked: "Mantieni le proporzioni", unlinked: "Cambia un lato alla volta",
    parts: "Parti", allParts: "Tutte le parti", part: "Parte", partsCount: "{count} parti",
    materials: "Materiali", search: "Cerca un materiale", allCategories: "Tutti", addMaterial: "Aggiungi una tua immagine", addColor: "Aggiungi un colore solido", noResults: "Nessun materiale con questo nome.",
    connectHint: "Trascina un materiale su una parte dell’oggetto.", materialAdded: "Aggiunto ai tuoi materiali. Trascinalo su una parte dell’oggetto.",
    editMaterial: "Rinomina o rimuovi", materialName: "Nome del materiale", forget: "Togli dai tuoi materiali", worn: "Questa scena lo sta usando",
    wholeHint: "Maiusc: tutto l’oggetto", nodeHint: "Trascina per collegare un’altra parte. Backspace (←) lo elimina.", endHint: "Trascina per spostare o scollegare",
    releaseToDisconnect: "Rilascia per scollegare", disconnect: "Scollega",
    scale: "Scala", rotation: "Rotazione", turn: "Per asse", turnHint: "Ruota solo i lati rivolti verso questo asse. Trascina di lato; con Maiusc va a passi di 15°.",
    shift: "Sposta (cm)", shiftHint: "Sposta la texture lungo questo asse. Trascina di lato; con Maiusc va a passi di 5 cm.",
    blend: "Fusione", blendHint: "Quanto sfumano fra loro i lati della texture", reset: "Reimposta le regolazioni della texture", color: "Colore",
    createRoom: "Crea la stanza 3D", roomIntro: "MoGe trasforma questa foto in una stanza 3D, dove gli oggetti prendono posto e misure reali.",
    opening: "Apro la foto…", saveNeedsRoom: "Prima crea la stanza 3D", "lost-room": "La stanza 3D di questa scena non è più in ComfyUI/output. Creala di nuovo: gli oggetti restano al loro posto.",
    waitingQueue: "In attesa nella coda di ComfyUI…", readingPhoto: "Leggo la foto…", loadingMoge: "Carico MoGe…",
    buildingRoom: "Ricostruisco la stanza in 3D…", loadingRoom: "Carico la stanza 3D…", uploading: "Carico i file…",
    measureHint: "Fai clic sulle due estremità di qualcosa di cui conosci la lunghezza, per esempio una porta.", measureLength: "Lunghezza reale", removeMeasure: "Togli questa misura",
    dragHint: "Trascina per guardarti intorno, usa la rotellina per lo zoom. L’immagine salvata usa sempre il punto di vista della foto.",
    "error-model": "Questo modello 3D non si può leggere: {name}", "error-material": "L’immagine di questo materiale non si può leggere: {name}",
    "error-photo": "La foto non si può aprire. Controlla l’immagine della stanza scelta nel nodo.", "error-editor": "L’editor non può avviarsi: {message}",
    "error-room": "La stanza 3D non è stata creata: {message}", "error-save": "La scena non è stata salvata: {message}",
    "unsupported-files": "Fra questi file non c’è un modello 3D. Usa GLB, GLTF, OBJ, FBX, STL, PLY, DAE, 3DS, 3MF, AMF, USD o VRML.",
    "unreadable-image": "Questa immagine non si può leggere. Usa un file JPG, PNG o WebP.", "too-large": "Il file è più grande di quanto ComfyUI accetti. Avvia ComfyUI con un --max-upload-size più alto.",
    upload: "ComfyUI non ha accettato il file.", queue: "ComfyUI non ha accettato il lavoro.", room: "MoGe non ha restituito una stanza.",
    "no-moge-nodes": "in questo ComfyUI mancano i nodi MoGe. Aggiorna ComfyUI.", "no-moge-model": "non c’è nessun modello MoGe. Metti moge_2_vitl_normal_fp16.safetensors in models/geometry_estimation.",
    "missing-model": "il modello {name} non si può leggere. Importalo di nuovo, oppure eliminalo e salva.",
    "too-many": "La scena ha {count} materiali diversi e il nodo ne può fornire {max}. Usa meno materiali.",
};

export const CATEGORIES = {
    en: {Fabric: "Fabric", Velvet: "Velvet", Wood: "Wood", Stone: "Stone", Metal: "Metal", Leather: "Leather", Plastic: "Plastic", "Glass and ceramic": "Glass and ceramic", Custom: "Yours"},
    it: {Fabric: "Tessuto", Velvet: "Velluto", Wood: "Legno", Stone: "Pietra", Metal: "Metallo", Leather: "Pelle", Plastic: "Plastica", "Glass and ceramic": "Vetro e ceramica", Custom: "I tuoi"},
};

/** Text in the language of ComfyUI, English for the ones without a translation. */
export function translator(language) {
    const texts = language === "it" ? it : en;
    return (name, values = {}) => (texts[name] ?? en[name] ?? name).replace(/\{(\w+)\}/g, (_match, key) => values[key] ?? "");
}
export const languages = {en, it};
