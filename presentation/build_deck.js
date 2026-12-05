const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const image_size = require("image-size");
const jszip = require("jszip");

const root = path.join(__dirname, "..");
const output = path.join(__dirname, "PONNI_semester_update.pptx");
const files = {
  title_pattern: path.join(root, "figures", "output", "title_pattern.png"),
  pattern: path.join(root, "figures", "output", "automaton_pattern.png"),
  roofline: path.join(root, "figures", "output", "roofline.png"),
  workspace_xor: path.join(root, "figures", "output", "workspace_xor.png"),
  workspace_levels: path.join(root, "figures", "output", "workspace_levels.png"),
  xor_inference: path.join(root, "xor", "results", "18731127", "inference_sweep.png"),
  xor_automaton: path.join(root, "xor", "results", "18731127", "automaton_sweep.png"),
  mnist_inference: path.join(root, "mnist", "results", "18736008", "inference_sweep.png"),
  mnist_classify: path.join(root, "mnist", "results", "18736008", "classify_sweep.png"),
  levels_best: path.join(root, "studies", "results", "20325212", "levels_best.png"),
  precision_gpu: path.join(root, "studies", "results", "20325212", "precision_gpu.png"),
  accuracy: path.join(root, "studies", "results", "20325212", "precision_accuracy.png"),
  tensor_cores: path.join(root, "studies", "results", "20325212", "supplementary_tensor_cores.png"),
};
const theme = {
  name: "PONNI semester update",
  colors: { //the order that the theme xml needs
    dk1: "1A1A1A", lt1: "FFFFFF", dk2: "55544F", lt2: "F1F3F6",
    accent1: "1C5CAB", accent2: "EB6834", accent3: "1BAF7A", accent4: "2A78D6", accent5: "E87BA4", accent6: "104281",
    hlink: "1C5CAB", folHlink: "5598E7",
  },
};
const slide_w = 13.333, margin = 0.6, content_w = slide_w - 2 * margin, top = 1.3;
const code_font = "Courier New";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.theme = { headFontFace: "Arial", bodyFontFace: "Arial" };
pres.title = "PONNI: neural-network inference in Kokkos kernels";
pres.subject = "Semester summary: PONNI demos, benchmarks and studies";
const scheme = pres.SchemeColor;
pres.defineSlideMaster({
  title: "TITLE",
  background: { color: scheme.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: margin, y: 1.55, w: 7.4, h: 2.3, fontSize: 36, bold: true,
      color: scheme.text1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "subtitle", type: "body", x: margin, y: 4.05, w: 7.2, h: 1.0, fontSize: 18,
      color: scheme.text2, valign: "top", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "byline", type: "body", x: margin, y: 5.75, w: 7.2, h: 0.4, fontSize: 15,
      color: scheme.text1, valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
});
for (const name of ["CONTENT", "BACKUP"]) { //slide number only, no footer text
  pres.defineSlideMaster({
    title: name,
    background: { color: scheme.background1 },
    margin: [0.5, 0.6, 0.6, 0.6],
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: margin, y: 0.42, w: content_w, h: 0.65, fontSize: 28,
        bold: true, color: scheme.text1, valign: "top", align: "left", margin: 0 }, text: "" } },
    ],
    slideNumber: { x: slide_w - margin - 1.0, y: 7.02, w: 1.0, h: 0.28, fontSize: 10, color: scheme.text2, align: "right", margin: 0 },
  });
}

function new_slide(master_name, section_title, title_text) {
  const slide = pres.addSlide({ masterName: master_name, sectionTitle: section_title });
  slide.addText(title_text, { placeholder: "title" });
  return slide;
}

function aspect(file) {
  const size = image_size.imageSize ? image_size.imageSize(fs.readFileSync(file)) : image_size(file);
  return size.width / size.height;
}

function picture(slide, file, x, y, { w, h, alt }) { //keeps the aspect ratio of the file; returns the box
  if (w === undefined) w = h * aspect(file);
  if (h === undefined) h = w / aspect(file);
  slide.addImage({ path: file, x, y, w, h, altText: alt });
  return { x, y, w, h };
}

function text(slide, content, options) {
  slide.addText(content, { isTextBox: true, margin: 0, color: scheme.text1, fontSize: 16, valign: "top", ...options });
}

function caption(slide, content, x, y, w, h = 0.3) {
  text(slide, content, { x, y, w, h, fontSize: 12, color: scheme.text2 });
}

function bullets(slide, head, items, options, gap = 12) { //head: an optional bold heading line; items: strings or arrays of runs
  const runs = head ? [{ text: head, options: { bold: true, breakLine: true, paraSpaceAfter: 8, fontSize: (options.fontSize || 16) + 2 } }] : [];
  items.forEach((item, i) => {
    const parts = Array.isArray(item) ? item : [{ text: item }];
    parts.forEach((part, j) => {
      const part_options = { ...(part.options || {}) };
      if (j === 0) Object.assign(part_options, { bullet: { indent: 18 }, paraSpaceAfter: i === items.length - 1 ? 0 : gap });
      if (j === parts.length - 1 && i < items.length - 1) part_options.breakLine = true;
      runs.push({ text: part.text, options: part_options });
    });
  });
  text(slide, runs, options);
}

function code(slide, lines, x, y, w, h, font_size = 12) {
  slide.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: scheme.background2 }, line: { type: "none" } });
  text(slide, lines.join("\n"), { x: x + 0.18, y: y + 0.15, w: w - 0.36, h: h - 0.3, fontFace: code_font, fontSize: font_size,
    lineSpacingMultiple: 1.05 });
}

function key_numbers(slide, items, y) { //a row of large numbers, each with a short label under it
  const gap = 0.3, width = (content_w - gap * (items.length - 1)) / items.length;
  items.forEach(([value, label], i) => {
    const x = margin + i * (width + gap);
    text(slide, value, { x, y, w: width, h: 0.45, fontSize: 26, bold: true, color: scheme.accent1 });
    text(slide, label, { x, y: y + 0.5, w: width, h: 0.55, fontSize: 14, color: scheme.text2 });
  });
}

{
  pres.addSection({ title: "Introduction" });
  const slide = pres.addSlide({ masterName: "TITLE", sectionTitle: "Introduction" });
  slide.addText("PONNI: Neural-Network Inference in Kokkos Kernels", { placeholder: "title" });
  slide.addText("Semester update: PONNI and PyTorch on A100 and Xeon", { placeholder: "subtitle" });
  slide.addText("Toby Cox · Clemson University · Fall 2026", { placeholder: "byline" });
  picture(slide, files.title_pattern, 8.55, 1.25, { w: 4.18, alt: "Diamond-shaped grid state of the 2D XOR automaton after 63 steps" });
  caption(slide, "XOR automaton, 63 steps (PONNI output)", 8.55, 5.55, 4.18);
  slide.addNotes("This semester, I examined PONNI. PONNI compiles a trained neural network into C++ code. This code runs inside " +
    "Kokkos kernels. I compared the speed of PONNI with the speed of PyTorch. First, I show what PONNI is and why a simulation code " +
    "can use it. Then I show which networks PONNI can compile. Then I show two test problems: a very small network and a larger " +
    "network. A roofline plot shows the cause of the results. At the end, I show two studies: workspace reduction and precision.");
}
{
  const slide = new_slide("CONTENT", "Introduction", "Motivation");
  bullets(slide, null, [
    "Surrogate for a slow local model (constitutive law at quadrature points)",
    "Millions of small calls per step",
    "ML frameworks: large host batches, one kernel per layer",
    "PONNI: the network is a device function",
  ], { x: margin, y: top + 0.05, w: 4.85, h: 4.2, fontSize: 20, valign: "middle" }, 20);
  const x = 5.9, w = slide_w - margin - x;
  text(slide, "PyTorch / LibTorch", { x, y: top + 0.05, w, h: 0.35, fontSize: 14, bold: true, color: scheme.text2 });
  code(slide, [
    "//1. put the input of each quadrature point into a batch",
    "parallel_for(nqp, KOKKOS_LAMBDA(int q) { X(q) = strain(q); });",
    "//2. call from the host: each layer kernel writes to memory",
    "auto Y = model.forward(X);",
    "//3. copy the results back",
    "parallel_for(nqp, KOKKOS_LAMBDA(int q) { stress(q) = Y(q); });",
  ], x, top + 0.45, w, 1.55);
  text(slide, "PONNI", { x, y: top + 2.3, w, h: 0.35, fontSize: 14, bold: true, color: scheme.text2 });
  code(slide, [
    "parallel_for(nqp, KOKKOS_LAMBDA(int q) {",
    "  ponni::SArray<double,6> eps, sig;  //voigt strain, stress",
    "  for (int i = 0; i < 6; i++) eps(i) = strain(q, i);",
    "  model.infer_one(eps, sig);         //inlined network",
    "  for (int i = 0; i < 6; i++) stress(q, i) = sig(i);",
    "});",
  ], x, top + 2.7, w, 1.55);
  caption(slide, "Schematic call sites", x, top + 4.35, w);
  slide.addNotes("The target is a surrogate model inside a simulation. An example is a material law at each quadrature point. " +
    "Our own parallel loops make these calls, with one small vector for each call. PyTorch and LibTorch use a different method. " +
    "You put many samples into one large batch and call the model from the host. The framework then launches one kernel for each " +
    "layer. Each kernel writes its output to memory. PONNI generates a device function. Thus, the kernel calls model.infer_one on its own data.");
}
{
  pres.addSection({ title: "PONNI" });
  const slide = new_slide("CONTENT", "PONNI", "What Is PONNI");
  const steps = [
    ["1  Train", "PyTorch", "Python"],
    ["2  Export", "ONNX file", "Graph + weights"],
    ["3  Compile", "kokkos_nn compile", "PONNI generator"],
    ["4  Output", "Model.hpp + weights.ponni", "C++ class + weight file"],
    ["5  Run", "Kokkos code", "CUDA, OpenMP, …"],
  ];
  const gap = 0.4, box_w = (content_w - gap * (steps.length - 1)) / steps.length, y = top + 0.2, boxH = 2.0;
  steps.forEach(([step, name, detail], i) => {
    const x = margin + i * (box_w + gap);
    slide.addText([
      { text: step, options: { fontSize: 13, color: scheme.text2, breakLine: true, paraSpaceAfter: 8 } },
      { text: name, options: { fontSize: 18, bold: true, color: scheme.text1, breakLine: true, paraSpaceAfter: 8 } },
      { text: detail, options: { fontSize: 15, color: scheme.text1 } },
    ], { shape: pres.shapes.RECTANGLE, x, y, w: box_w, h: boxH, fill: { color: scheme.background2 }, line: { type: "none" },
      margin: 9, valign: "top", objectName: `pipeline step ${i + 1}` });
    if (i < steps.length - 1) {
      slide.addShape(pres.shapes.LINE, { x: x + box_w + 0.06, y: y + boxH / 2, w: gap - 0.12, h: 0,
        line: { color: scheme.text2, width: 1.25, endArrowType: "triangle" } });
    }
  });
  const columns = [
    ["Origin", ["Matt Norman (ORNL)", "Built on Kokkos", "C++ templates or ONNX generator"]],
    ["Compile time / run time", ["Layer sizes, operations: compiled in", "Weights: read at run time"]],
    ["Data layout", ["Feature-major (features × batch)", "Coalesced GPU loads"]],
  ];
  const col_gap = 0.4, col_w = (content_w - col_gap * 2) / 3;
  columns.forEach(([head, items], i) => {
    bullets(slide, head, items, { x: margin + i * (col_w + col_gap), y: top + 2.75, w: col_w, h: 2.9, fontSize: 19 }, 10);
  });
  slide.addNotes("Matt Norman at Oak Ridge National Laboratory wrote PONNI on top of Kokkos. PONNI means POrtable Neural Network " +
    "Inferencing. Our pipeline has five steps. We train the network in PyTorch and export it to ONNX. Then the PONNI generator makes a " +
    "header and a weights file. The header is standard Kokkos code. Thus, the same source compiles for CUDA or OpenMP. The header " +
    "contains the shape of the network as constants. The program reads only the weights at run time. A fingerprint makes sure that " +
    "the weights agree with the header. A batch is in feature-major order, so adjacent GPU threads read adjacent samples.");
}
{
  const slide = new_slide("CONTENT", "PONNI", "Supported Networks");
  const y = top + 0.2, h = 4.1, left_w = 6.5, right_x = margin + left_w + 0.4, right_w = slide_w - margin - right_x;
  slide.addShape(pres.shapes.RECTANGLE, { x: margin, y, w: left_w, h, fill: { color: scheme.background2 }, line: { type: "none" } });
  slide.addShape(pres.shapes.RECTANGLE, { x: right_x, y, w: right_w, h, fill: { color: scheme.background2 }, line: { type: "none" } });
  bullets(slide, "Supported", [
    "Dense layers (Gemm, MatMul)",
    "12 activations (ReLU, tanh, GELU, …)",
    "Softmax, LogSoftmax",
    "BatchNorm, LayerNorm",
    "Residual add, concat, reshape",
    "float, double; FP16 on GPU",
  ], { x: margin + 0.3, y: y + 0.3, w: left_w - 0.6, h: h - 0.45, fontSize: 19 }, 10);
  bullets(slide, "Not supported", [
    "Convolution, pooling",
    "Quantized or FP8 models",
    "More than one input or output",
    "Variable feature sizes",
  ], { x: right_x + 0.3, y: y + 0.3, w: right_w - 0.6, h: h - 0.45, fontSize: 19 }, 10);
  text(slide, "FEM fit: fixed-size local maps (strain → stress)", { x: margin, y: y + h + 0.4, w: content_w, h: 0.5, fontSize: 20 });
  slide.addNotes("This list comes from the ONNX operator list of PONNI. PONNI compiles multilayer perceptrons. These can have " +
    "residual connections, normalization, and the usual activation functions: ReLU, tanh, sigmoid, GELU, SiLU, ELU, SELU, LeakyReLU, " +
    "HardSigmoid, HardSwish, Mish, and Softplus. PONNI removes dropout. PONNI cannot compile convolutions, quantized models, or FP8 " +
    "models. A network must have one input tensor and one output tensor. Each feature dimension must be a constant at compile time. " +
    "For us, the network is a local map, for example a constitutive model. It is not an operator on a full field.");
}
{
  const slide = new_slide("CONTENT", "PONNI", "Generated Code");
  const code_w = 6.9;
  code(slide, [
    "KOKKOS_INLINE_FUNCTION",
    "void infer_one(ponni::SArray<Scalar,4> const & inputs,",
    "               ponni::SArray<Scalar,1> & outputs) const {",
    "  Scalar y = parameters_(40);            //output bias",
    "  for (int h = 0; h < 8; h++) {          //hidden units",
    "    Scalar hidden = parameters_(0 + h);  //hidden bias",
    "    for (int i = 0; i < 4; i++)",
    "      hidden += parameters_(8 + 4*h + i) * inputs(i);",
    "    hidden = apply_tanh(hidden);",
    "    y += parameters_(41 + h) * hidden;   //streamed",
    "  }",
    "  outputs(0) = y;",
    "}",
  ], margin, top + 0.15, code_w, 3.45, 13.5);
  caption(slide, "infer_one, XOR network (shortened)", margin, top + 3.7, code_w);
  const x = margin + code_w + 0.45, w = slide_w - margin - x;
  text(slide, "Inference functions", { x, y: top + 0.1, w, h: 0.4, fontSize: 18, bold: true });
  const name = (value) => ({ text: value, options: { fontFace: code_font } });
  bullets(slide, null, [
    [name("infer_one"), { text: ": one sample (in your kernel)" }],
    [name("infer_batch"), { text: ": loop over infer_one" }],
    [name("infer_batch_half2"), { text: ": FP16 (GPU)" }],
    "One thread per sample",
    "No shared weights",
  ], { x, y: top + 0.65, w, h: 2.1, fontSize: 16 }, 10);
  slide.addShape(pres.shapes.RECTANGLE, { x, y: top + 2.85, w, h: 0.75, fill: { color: scheme.background2 }, line: { type: "none" } });
  text(slide, "Same speed: 53.2 and 52.6 G samples/s (A100, XOR)", { x: x + 0.2, y: top + 2.85, w: w - 0.4, h: 0.75, fontSize: 16,
    valign: "middle" });
  slide.addNotes("This is the generated function for our XOR network. I made the variable names shorter. The code is scalar code. " +
    "Each loop limit is a constant, and one parameter array holds all the weights. The code adds each hidden value to the output " +
    "immediately. There are three functions for inference. A simulation calls infer_one inside its own kernel. infer_batch is a " +
    "parallel loop over infer_one, and we measured the same speed for the two functions. infer_batch_half2 is an FP16 function for the " +
    "GPU only, with two samples in each __half2. Each thread reads all the weights. This fact is important later.");
}
{
  pres.addSection({ title: "Workspace reduction" });
  const slide = new_slide("CONTENT", "Workspace reduction", "Workspace Reduction");
  const fig = picture(slide, files.workspace_xor, margin, top, { w: 10.6, alt: "The XOR network: level 1 stores 8 hidden values, and levels 2 to 5 stream one value at a time" });
  caption(slide, "XOR network (4-8-1)", margin, fig.y + fig.h + 0.02, fig.w);
  const items = [
    ["Workspace", ["Values one thread holds", "GPU: registers, local memory", "CPU: stack"]],
    ["Stream (levels 2–3)", ["Value goes to the next layer", "No storage"]],
    ["Recalculate (levels 4–5)", ["Shared layer calculated again", "No storage"]],
  ];
  const gap = 0.4, col_w = (content_w - gap * 2) / 3, y = fig.y + fig.h + 0.45;
  items.forEach(([head, list], i) => {
    bullets(slide, head, list, { x: margin + i * (col_w + gap), y, w: col_w, h: 7.0 - y, fontSize: 16 }, 4);
  });
  slide.addNotes("The compiler option --workspace-reduction-aggressiveness has five levels. The default is level 3. The level sets " +
    "how many values between the layers each thread must keep. At level 1, the XOR network calculates all 8 hidden values into an " +
    "array. Then it reads them again. At level 2 and higher, the code adds each hidden value to the output immediately. Thus, the " +
    "code stores no values. XOR has only one pair of layers and no branches. Thus, levels 2 to 5 generate the same code, byte for byte. " +
    "Levels 4 and 5 calculate a shared layer again for each layer that uses it, instead of storing it. " +
    "The weights and the calculated function do not change.");
}
{
  const slide = new_slide("CONTENT", "Workspace reduction", "Workspace Levels 1–5");
  const h = 5.15, x = (slide_w - h * aspect(files.workspace_levels)) / 2; //centered: the figure is narrower than the content area
  picture(slide, files.workspace_levels, x, top + 0.05, { h, alt: "PONNI WorkspaceLevels test network at levels 1 to 5 with stored, streamed and recalculated layers" });
  caption(slide, "PONNI WorkspaceLevels test network (box: layer width)", x, top + h + 0.12, h * aspect(files.workspace_levels));
  slide.addNotes("PONNI has a test network that uses all five levels. Its weights are not trained. It has a chain of three layers, " +
    "a layer that feeds two branches, and a layer that feeds three branches. Each box is a dense layer, and the number is its output " +
    "width. Level 2 streams only the layers that feed the output. Level 3 is the default. It streams all the pairs of layers that it " +
    "can. Level 4 does not store the 30-wide layer. It calculates this layer again for each of the two layers that use it. Level 5 " +
    "does the same for the 25-wide layer, which feeds three layers. The storage decreases from 66 to 36 floats per sample. But the " +
    "multiply-adds increase by 360 and 960. Level 1 has 2,090 multiply-adds. The outputs are the same at all levels.");
}
{
  const slide = new_slide("CONTENT", "Workspace reduction", "Workspace Level Cost");
  const fig = picture(slide, files.levels_best, margin, top + 0.1, { w: 5.6, alt: "Best time per sample relative to level 1 for CPU and GPU" });
  caption(slide, "Time relative to level 1 (FP32)", margin, fig.y + fig.h + 0.1, fig.w);
  const x = margin + fig.w + 0.5, w = slide_w - margin - x;
  const head = ["Level", "Floats stored", "Extra multiply-adds", "CPU time", "GPU time", "GPU regs"];
  const data = [["1", "66", "0", "1.00", "1.00", "80"], ["2", "66", "0", "0.97", "0.97", "80"], ["3", "63", "0", "0.97", "0.96", "96"],
    ["4", "61", "360", "1.16", "0.95", "56*"], ["5", "36", "960", "1.52", "1.11", "71"]];
  const none = { type: "none" }, rule = { type: "solid", pt: 1, color: theme.colors.dk1 };
  const rows = [head.map((cell, i) => ({ text: cell, options: { bold: true, color: scheme.text2, fontSize: 13, align: i ? "right" : "left",
    border: [none, none, rule, none] } }))].concat(data.map((row, r) => row.map((cell, i) => ({ text: cell, options: {
    fontSize: 15, align: i ? "right" : "left", border: [none, none, r === data.length - 1 ? rule : none, none] } }))));
  slide.addTable(rows, { x, y: top + 0.1, w, colW: [0.75, 1.15, 1.25, 1.0, 1.0, w - 5.15], rowH: [0.62, 0.4, 0.4, 0.4, 0.4, 0.4],
    margin: [3, 6, 3, 6], color: scheme.text1, valign: "middle" });
  caption(slide, "* plus 248 B stack per thread", x, top + 2.85, w);
  bullets(slide, null, [
    "Levels 2–3: no cost",
    "Levels 4–5: +17% and +46% multiply-adds",
    "CPU: up to 1.5× slower",
    "GPU: level 4 fastest, level 5 +11%",
    "Default (3): a good choice",
  ], { x, y: top + 3.35, w, h: 2.4, fontSize: 17 }, 8);
  slide.addNotes("We measured the time of the test network at each level. Levels 2 and 3 have no cost and are 3% faster. Levels 4 " +
    "and 5 add arithmetic. On the CPU, the arithmetic latency sets the speed. Thus, the time increases by 16% and 52%. The GPU " +
    "hides most of this cost. Level 4 is the fastest level on the GPU, even with 248 bytes of stack per thread, and level 5 is 11% " +
    "slower. Thus, the default level is a good selection. Use the higher levels only when the storage for each thread is the limit. " +
    "This storage is registers or local memory.");
}
{
  pres.addSection({ title: "Benchmarks" });
  const slide = new_slide("CONTENT", "Benchmarks", "Test 1: XOR Automaton");
  bullets(slide, null, [
    "Network: 4 → 8 (tanh) → 1",
    "Trained in PyTorch: parity of 4 bits",
    "Each cell: next = N ⊕ S ⊕ E ⊕ W",
    "A stencil, like a quadrature-point loop",
    "Correct output for all cells and steps",
  ], { x: margin, y: top + 0.2, w: 5.4, h: 3.55, fontSize: 20, valign: "middle" }, 18);
  const fig = picture(slide, files.pattern, 6.13, top + 0.2, { w: slide_w - margin - 6.13, alt: "Automaton state after 63 and 64 steps. After 64 steps, four copies of the start F remain." });
  caption(slide, "Network output, 255 × 255 grid", fig.x, fig.y + fig.h + 0.1, fig.w);
  slide.addNotes("We selected a test problem that is similar to our real application. In the test problem, a grid kernel calls a " +
    "small network, and we know the correct answer. The next state of each cell is the XOR of its four neighbors. A 4-8-1 network " +
    "that we trained in PyTorch calculates this value. The images show the real output, from one 'F' at the start. The grid is " +
    "periodic, and the images show the center 145 by 145 cells. After 64 steps, a power of two, this rule gives four copies of " +
    "the start pattern. This is a good visual check. The network output was correct in all runs.");
}
{
  const slide = new_slide("CONTENT", "Benchmarks", "Test 1 Results: XOR");
  picture(slide, files.xor_inference, margin, top, { w: 11.0, alt: "XOR inference time per sample as a function of batch size on CPU and GPU for PONNI, PyTorch and LibTorch" });
  key_numbers(slide, [
    ["14×", "GPU, large batches"],
    ["3.1 µs", "GPU, batch of 1 (PyTorch: 31–106 µs)"],
    ["17×", "GPU, automaton kernel"],
    ["6× slower", "CPU, large batches"],
  ], 5.78);
  slide.addNotes("The plot shows the time per sample as a function of batch size. A lower value is better. The CPU is at the left, " +
    "and the GPU is at the right. On the GPU, PONNI is faster at all batch sizes. At large batches, PONNI is 14 times faster: 53 " +
    "compared with 3.9 G samples per second. At batch size one, a call takes 3 microseconds. PyTorch and LibTorch take 31 to 106 " +
    "microseconds. Inside the automaton kernel, PONNI is 17 times faster. PyTorch must use separate operations for the neighbor reads, " +
    "for each layer, and for the threshold. On the CPU, PONNI is faster below 10,000 samples. At large batches, LibTorch is 6 times " +
    "faster: 1.26 compared with 7.6 ns. A possible cause is that PONNI calculates tanh for one value at a time.");
}
{
  const slide = new_slide("CONTENT", "Benchmarks", "Test 2 Results: MNIST (784-128-10)");
  picture(slide, files.mnist_inference, margin, top, { w: 11.0, alt: "MNIST inference time per image as a function of batch size on CPU and GPU for PONNI, PyTorch and LibTorch" });
  key_numbers(slide, [
    ["22×", "PyTorch faster, GPU"],
    ["75×", "PyTorch faster, CPU"],
    ["3.1 ms", "GPU, batch of 1"],
    ["97.73%", "Accuracy, all runs"],
  ], 5.78);
  slide.addNotes("MNIST is a standard benchmark of handwritten digits. The input is an image of 28 by 28 pixels. The output is ten " +
    "class scores. We used the TensorFlow quickstart network: 784 inputs, 128 hidden ReLU units, and 10 outputs. This network has " +
    "approximately 100,000 multiply-adds per image. XOR has 40. For this network, the result is the opposite. PyTorch is 22 times " +
    "faster on the GPU, 269 compared with 12.4 ns per image, and 75 times faster on the CPU. PONNI and PyTorch give the same " +
    "prediction for all 10,000 test images. At batch size one, PONNI takes 3 milliseconds, because one GPU thread does all the work.");
}
{
  const slide = new_slide("CONTENT", "Benchmarks", "Roofline: A100, FP32");
  const fig = picture(slide, files.roofline, margin, top, { w: 6.5, alt: "Roofline of the A100 at FP32 with PONNI and PyTorch points for XOR, WorkspaceLevels and MNIST" });
  caption(slide, "Datasheet peaks; input and output bytes only", margin, fig.y + fig.h + 0.05, fig.w);
  const x = margin + fig.w + 0.5, w = slide_w - margin - x;
  bullets(slide, null, [
    "XOR: memory-bound. PONNI 55%, PyTorch 4%",
    "MNIST: compute-bound. PyTorch 84%, PONNI 4%",
    "PONNI: no weight sharing between samples",
    "MNIST input in local memory: 1.5 loads per FMA",
    "Narrow layers (WorkspaceLevels): 29%",
  ], { x, y: top, w, h: fig.h, fontSize: 19, valign: "middle" }, 18);
  slide.addNotes("A roofline shows the two tests on one plot. The peaks come from the NVIDIA A100 datasheet: 19.5 TFLOP/s at FP32 " +
    "and 1,935 GB/s. The x axis is the arithmetic intensity. It counts only the necessary data: the inputs and the outputs. One " +
    "multiply-add is 2 FLOP, and the activations are not counted. Thus, it is the best case for all software. XOR is at the left of " +
    "the ridge. Thus, memory bandwidth limits XOR. PONNI gets 55% of the bandwidth limit, because all its values are in registers. " +
    "PyTorch writes the output of each layer to memory. The compute peak limits MNIST. The GEMM of PyTorch gets 84% of peak, because " +
    "it uses each weight for many samples. PONNI uses one thread for each sample. Thus, it cannot do this, and it gets 4%. The 3 KB " +
    "input of each thread is in local memory. The WorkspaceLevels network has narrow layers and gets 29%. Thus, the performance of " +
    "PONNI decreases when the layers become wider.");
}
{
  pres.addSection({ title: "Precision" });
  const slide = new_slide("CONTENT", "Precision", "Precision: Speed (GPU)");
  picture(slide, files.precision_gpu, margin, top, { w: 11.0, alt: "GPU inference time per sample by precision for XOR and MNIST" });
  key_numbers(slide, [
    ["2.1×", "FP16 speedup, MNIST"],
    ["1.8×", "FP64 slowdown, MNIST"],
    ["≈ 1×", "FP64 cost on CPU"],
    ["No FP8", "Not supported"],
  ], 5.78);
  slide.addNotes("We compiled the two networks at FP64, FP32, and FP16. FP16 uses the half2 function of PONNI, with two samples in " +
    "each register pair. FP16 makes PONNI two times faster for MNIST on the GPU: 270 to 129 ns per image. FP64 makes PONNI 1.8 times " +
    "slower for MNIST on the GPU, and 3.3 times slower for XOR. On the CPU, FP64 has no cost for PONNI: 5,779 and 5,759 ns. A sequence " +
    "of dependent adds sets the speed, not the data width. We did not use FP8, because PONNI generates only float or double code and " +
    "cannot compile quantized ONNX operators. The plot shows PyTorch at FP32 without tensor cores. This is the correct comparison. " +
    "The PyTorch FP16 and FP64 runs used tensor cores. The backup slides show them.");
}
{
  const slide = new_slide("CONTENT", "Precision", "Precision: Accuracy");
  const fig = picture(slide, files.accuracy, margin, top, { w: 11.2, alt: "Maximum logit error compared with an FP64 reference for each implementation and precision, with accuracy" });
  bullets(slide, null, [
    "PONNI FP16 maximum error: 0.12 (MNIST), 0.014 (XOR)",
    "No changed predictions: 97.73% and 16/16 at all precisions",
  ], { x: margin, y: fig.y + fig.h + 0.2, w: content_w, h: 0.8, fontSize: 17 }, 6);
  slide.addNotes("We measured the accuracy with a float64 NumPy reference. This reference uses the same weights. The errors agree " +
    "with the precision. FP64 gives approximately 1e-14, FP32 gives 1e-5, and PONNI FP16 gives 0.1. PONNI FP16 adds the values in " +
    "half precision. These errors are small compared with the difference between the classes. Thus, no error changes a prediction. " +
    "All implementations and precisions get 97.73% on MNIST and all 16 XOR cases correct.");
}
{
  pres.addSection({ title: "Summary" });
  const slide = new_slide("CONTENT", "Summary", "Summary");
  const left_w = 6.6;
  bullets(slide, "Results", [
    "Small networks: 14–17× faster than PyTorch (GPU)",
    "Wide layers: PyTorch 22× (GPU) to 75× (CPU) faster",
    "Workspace levels 2–3: no cost",
    "FP16: 2× faster, same predictions",
  ], { x: margin, y: top + 0.35, w: left_w, h: 4.0, fontSize: 20 }, 22);
  const x = margin + left_w + 0.45, w = slide_w - margin - x;
  slide.addShape(pres.shapes.RECTANGLE, { x, y: top + 0.05, w, h: 4.3, fill: { color: scheme.background2 }, line: { type: "none" } });
  bullets(slide, "Next steps", [
    "Material-law surrogate in an FEM kernel",
    "Width sweep (4 to 512): find the crossover",
    "Nsight Compute profiles (not on Palmetto)",
    "Other activations on the CPU",
    "Weight sharing for wide layers",
  ], { x: x + 0.3, y: top + 0.35, w: w - 0.6, h: 3.9, fontSize: 18 }, 14);
  slide.addNotes("PONNI is the correct tool when our own kernels call a small network. This is the case for a surrogate closure. " +
    "PONNI is not the correct tool for wide layers and large batches. For these, the GEMM of a framework is faster, because it uses " +
    "each weight for many samples. Next, I will put a real material-law surrogate into an FEM kernel. I will also find the network " +
    "width where PONNI and PyTorch have the same speed. I will also get Nsight Compute profiles on a different computer, because " +
    "Palmetto locks the GPU counters. On the CPU, PONNI calculates tanh for one value at a time, so other activations can be faster.");
}
{
  pres.addSection({ title: "Backup" });
  const slide = new_slide("BACKUP", "Backup", "Method and Hardware");
  const col_w = (content_w - 0.5) / 2;
  bullets(slide, "Hardware and software", [
    "NVIDIA A100 80GB PCIe",
    "Intel Xeon Platinum 8358 (20 OpenMP threads)",
    "Kokkos 5.2 (CUDA 12.3, OpenMP)",
    "PyTorch 2.14, LibTorch (CUDA 12.6)",
    "TF32 off: FP32 on CUDA cores",
  ], { x: margin, y: top + 0.2, w: col_w, h: 5.3, fontSize: 19 }, 14);
  bullets(slide, "Measurement", [
    "Median of 5 trials, at least 0.1 s each",
    "Warm-up, then fence or synchronize",
    "Time per sample = call time / batch size",
    "Same batch for each call",
    "XOR: 0 incorrect. MNIST: 0 of 10,000 different",
    "Slurm jobs 18731127, 18736008, 20325212",
  ], { x: margin + col_w + 0.5, y: top + 0.2, w: col_w, h: 5.3, fontSize: 19 }, 14);
  slide.addNotes("This slide gives the details of the measurements, for questions. The benchmark uses the same batch for each call. " +
    "Thus, medium batches can remain in the cache. We mark the runs that used tensor cores.");
}
{
  const slide = new_slide("BACKUP", "Backup", "Automaton Step (XOR)");
  const fig = picture(slide, files.xor_automaton, margin, top, { w: 11.0, alt: "Automaton step time per cell as a function of grid size on CPU and GPU" });
  caption(slide, "Time per cell, one automaton step", margin, fig.y + fig.h + 0.1, content_w);
  slide.addNotes("This plot shows the full automaton step, not only inference: read four neighbors, run the network, and apply the threshold. " +
    "PONNI calls infer_one inside the stencil kernel and does all the work in one kernel. PyTorch uses a sequence of operations. " +
    "On the GPU, PONNI is 17 times faster.");
}
{
  const slide = new_slide("BACKUP", "Backup", "MNIST Classification");
  const fig = picture(slide, files.mnist_classify, margin, top, { w: 11.0, alt: "MNIST classification time per image as a function of batch size on CPU and GPU" });
  caption(slide, "Pixels to label, time per image", margin, fig.y + fig.h + 0.1, content_w);
  slide.addNotes("Classification also reads 8-bit pixels, scales them by 1/255, and finds the argmax. One kernel for all the work decreases the " +
    "difference a little. PONNI takes 248 ns. torch.compile takes 15.6 ns, and eager PyTorch takes 19.9 ns. Thus, the difference is " +
    "12 to 16 times, not 22 times.");
}
{
  const slide = new_slide("BACKUP", "Backup", "Tensor Cores (PyTorch)");
  const fig = picture(slide, files.tensor_cores, margin, top, { h: 5.3, alt: "GPU time per sample by precision, with the PyTorch tensor-core runs" });
  bullets(slide, null, [
    "PyTorch FP16, FP64: tensor cores",
    "PONNI: scalar or half2 only",
    "MNIST FP16: 1.85 ns (PyTorch), 129 ns (PONNI)",
  ], { x: fig.x + fig.w + 0.4, y: top + 0.3, w: slide_w - margin - (fig.x + fig.w + 0.4), h: 4.8, fontSize: 16 }, 14);
  slide.addNotes("On the A100, the FP16 and FP64 matrix multiplies of PyTorch use tensor cores: cuBLAS and CUTLASS tensor-op kernels. " +
    "The main precision figure does not show these runs. The generated code of PONNI does not use tensor cores. With tensor cores, " +
    "PyTorch FP16 is 70 times faster than PONNI FP16 for MNIST.");
}
{
  const slide = new_slide("BACKUP", "Backup", "MNIST: Compiled Code");
  const col_w = (content_w - 0.5) / 2;
  bullets(slide, "GPU (A100)", [
    "Input (3,136 B) in local memory",
    "1.5 loads per FMA",
    "Long chain of dependent FMAs",
    "4% of FP32 peak",
  ], { x: margin, y: top + 0.2, w: col_w, h: 5.3, fontSize: 19 }, 14);
  bullets(slide, "CPU (Xeon 8358)", [
    "Vector multiplies, scalar adds",
    "Each add waits for the previous add",
    "1% of peak",
    "-ffast-math: 106 → 28.9 µs per image",
    "Single-thread LibTorch: 11.7 µs per image",
  ], { x: margin + col_w + 0.5, y: top + 0.2, w: col_w, h: 5.3, fontSize: 19 }, 14);
  slide.addNotes("This slide gives evidence from the compiled binaries for the roofline slide. On the GPU, the 784-float input of " +
    "each thread is a per-thread array, so it is in local memory (cuobjdump: 3,136 bytes of stack, no shared memory). The inner loop " +
    "has 16 FFMA instructions, 16 global loads, and 8 local 64-bit loads. On the CPU, the hot loop uses vmulps for the multiplications " +
    "but adds the products one at a time with vaddss, because the compiler must not change the order of a floating-point sum. With " +
    "-ffast-math, one core takes 28.9 microseconds per image, not 106. Single-thread LibTorch takes 11.7. Nsight Compute can confirm " +
    "these data on the GPU.");
}

pres.writeFile({ fileName: output }).then(async () => { //pptxgenjs writes the office colors, so put the deck colors into the theme
  const zip = await jszip.loadAsync(fs.readFileSync(output));
  const theme_file = "ppt/theme/theme1.xml";
  const scheme_xml = `<a:clrScheme name="${theme.name}">` +
    Object.entries(theme.colors).map(([key, value]) => `<a:${key}><a:srgbClr val="${value}"/></a:${key}>`).join("") + "</a:clrScheme>";
  const xml = (await zip.file(theme_file).async("string"))
    .replace(/<a:clrScheme [^>]*>[\s\S]*?<\/a:clrScheme>/, scheme_xml)
    .replace(/(<a:theme [^>]*name=")[^"]*"/, `$1${theme.name}"`);
  zip.file(theme_file, xml);
  fs.writeFileSync(output, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
  console.log(`wrote ${output}`);
});
