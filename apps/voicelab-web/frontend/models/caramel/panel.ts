import { element, labeled } from "../../components/dom.js";
import type { ControlPanel } from "../../components/panel.js";
import type { Emit, Model, VoiceSession } from "../../domain/session.js";
import { SpeechForm } from "../synthesis/form.js";
import { SynthesisSession } from "../synthesis/session.js";
import { schedules, tones, voices, type Delivery, type Request } from "./request.js";

const deliveries = new Map<string, Delivery>([
  ["Stream one take", { stream: true, best_of: 1 }],
  ["One mastered take", { stream: false, best_of: 1 }],
  ["Best of 2", { stream: false, best_of: 2 }],
  ["Best of 3", { stream: false, best_of: 3 }],
  ["Best of 4", { stream: false, best_of: 4 }],
]);

export class CaramelPanel implements ControlPanel {
  private readonly form = new SpeechForm();
  readonly element = this.form.element;
  private readonly text = element("textarea");
  private readonly delivery = element("select");
  private readonly textField = labeled("Text to speak", this.text,
    "Use <p:200>, <p:500>, or <p:900> to suggest a short, medium, or long pause.");
  private readonly request: () => Request;

  constructor(private readonly model: Extract<Model, { id: "caramel" }>) {
    this.text.maxLength = 2000;
    this.text.rows = 3;
    this.text.required = true;
    this.text.value = "Hello. <p:500> This is Voice Lab.";
    this.element.append(this.textField);
    const voice = this.form.choice("Voice", voices, "caramel-2-female");
    const tone = this.form.choice("Tone", tones, "normal");
    for (const label of deliveries.keys()) this.delivery.append(element("option", "", label));
    this.delivery.value = "Best of 4";
    this.element.append(labeled("Delivery", this.delivery,
      "Streaming plays audio as it arrives. Other modes play the selected take after mastering."));
    const advanced = this.form.section("Generation controls");
    const seed = advanced.integer("Seed", 697, 0, 4294967295);
    const steps = advanced.optionalInteger("Flow steps (7 for streaming, 16 otherwise)", 2, 64);
    const schedule = advanced.choice("Guidance schedule", schedules, "cosine125_180");
    const frames = advanced.integer("Frame limit (160 ms each)", 4096, 1, 4096);
    this.request = () => {
      const text = this.text.value;
      if (text.trim() === "" || text.length > this.text.maxLength) throw new Error("Enter up to 2000 characters to speak.");
      const mode = deliveries.get(this.delivery.value);
      if (mode === undefined) throw new Error("Select a delivery mode.");
      return {
        ...mode, text, voice: voice(), tone: tone(), seed: seed(), schedule: schedule(),
        steps: steps() ?? (mode.stream ? 7 : 16), max_frames: frames(),
      };
    };
  }

  prepareConversation(): void {
    if (this.textField.hidden) return;
    this.textField.hidden = true;
    this.delivery.value = "Stream one take";
  }
  async conversationConfig(): Promise<Request> { return this.request(); }
  createSession(emit: Emit): VoiceSession {
    return new SynthesisSession({ model: this.model, request: this.request }, emit);
  }
  setDisabled(disabled: boolean): void {
    this.form.setDisabled(disabled);
    this.text.disabled = this.delivery.disabled = disabled;
  }
  dispose(): void { this.element.remove(); }
}
