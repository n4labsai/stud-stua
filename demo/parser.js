// Deterministic FunctionGemma call parser + default STUD schemas & STUA tools for browser runtime.

export const STUD_PREFIX = "extract_";
const ESC = "<escape>";

export const DEFAULT_STUD_SCHEMAS = [
  {
    name: "reminder",
    description: "A thing the speaker wants to be reminded of.",
    parameters: {
      type: "object",
      properties: {
        text: { type: "string" },
        due_datetime: { type: "string", description: "YYYY-MM-DDTHH:MM:SS" },
        recurrence: { type: "string", enum: ["none", "daily", "weekdays", "weekly", "monthly", "yearly"] }
      },
      required: ["text"]
    }
  },
  {
    name: "calendar_event",
    description: "A meeting, appointment or event with a time.",
    parameters: {
      type: "object",
      properties: {
        title: { type: "string" },
        start_datetime: { type: "string" },
        end_datetime: { type: "string" },
        location: { type: "string" },
        attendees: { type: "array", items: { type: "string" } }
      },
      required: ["title", "start_datetime"]
    }
  },
  {
    name: "todo",
    description: "A task without a precise time.",
    parameters: {
      type: "object",
      properties: {
        task: { type: "string" },
        due_date: { type: "string" },
        priority: { type: "string", enum: ["low", "medium", "high"] },
        list: { type: "string" }
      },
      required: ["task"]
    }
  },
  {
    name: "expense",
    description: "Money spent or owed.",
    parameters: {
      type: "object",
      properties: {
        amount: { type: "number" },
        currency: { type: "string" },
        merchant: { type: "string" },
        category: { type: "string", enum: ["food", "groceries", "transport", "housing", "utilities", "shopping", "health", "entertainment", "travel", "other"] },
        date: { type: "string" }
      },
      required: ["amount", "currency"]
    }
  },
  {
    name: "note",
    description: "Free-form information worth saving.",
    parameters: {
      type: "object",
      properties: {
        content: { type: "string" },
        tags: { type: "array", items: { type: "string" } }
      },
      required: ["content"]
    }
  },
  {
    name: "fact",
    description: "Any durable fact as subject/attribute/value.",
    parameters: {
      type: "object",
      properties: {
        subject: { type: "string" },
        attribute: { type: "string" },
        value: { type: "string" }
      },
      required: ["subject", "attribute", "value"]
    }
  }
];

export const DEFAULT_STUA_TOOLS = [
  {
    name: "create_reminder",
    description: "Create a reminder that fires at a time.",
    parameters: {
      type: "object",
      properties: {
        text: { type: "string" },
        datetime: { type: "string" },
        recurrence: { type: "string", enum: ["none", "daily", "weekdays", "weekly", "monthly", "yearly"] }
      },
      required: ["text", "datetime"]
    }
  },
  {
    name: "create_calendar_event",
    description: "Add an event to the calendar.",
    parameters: {
      type: "object",
      properties: {
        title: { type: "string" },
        start_datetime: { type: "string" },
        end_datetime: { type: "string" },
        location: { type: "string" },
        attendees: { type: "array", items: { type: "string" } }
      },
      required: ["title", "start_datetime"]
    }
  },
  {
    name: "add_todo",
    description: "Add an item to a to-do list.",
    parameters: {
      type: "object",
      properties: {
        task: { type: "string" },
        due_date: { type: "string" },
        priority: { type: "string", enum: ["low", "medium", "high"] },
        list: { type: "string" }
      },
      required: ["task"]
    }
  },
  {
    name: "save_note",
    description: "Save a note.",
    parameters: {
      type: "object",
      properties: {
        content: { type: "string" },
        tags: { type: "array", items: { type: "string" } }
      },
      required: ["content"]
    }
  },
  {
    name: "send_message",
    description: "Send a text message to a contact.",
    parameters: {
      type: "object",
      properties: {
        recipient: { type: "string" },
        body: { type: "string" },
        channel: { type: "string", enum: ["sms", "whatsapp", "telegram", "email"] }
      },
      required: ["recipient", "body"]
    }
  },
  {
    name: "set_timer",
    description: "Start a countdown timer.",
    parameters: {
      type: "object",
      properties: {
        duration_seconds: { type: "integer" },
        label: { type: "string" }
      },
      required: ["duration_seconds"]
    }
  },
  {
    name: "set_alarm",
    description: "Set an alarm clock.",
    parameters: {
      type: "object",
      properties: {
        time: { type: "string", description: "HH:MM 24h" },
        label: { type: "string" },
        days: { type: "array", items: { type: "string" } }
      },
      required: ["time"]
    }
  },
  {
    name: "log_expense",
    description: "Record an expense in the budget.",
    parameters: {
      type: "object",
      properties: {
        amount: { type: "number" },
        currency: { type: "string" },
        merchant: { type: "string" },
        category: { type: "string" }
      },
      required: ["amount", "currency"]
    }
  }
];

export function schemasToTools(schemas) {
  return schemas.map((s) => ({
    type: "function",
    function: {
      name: s.name.startsWith(STUD_PREFIX) ? s.name : `${STUD_PREFIX}${s.name}`,
      description: `Extract a \`${s.name}\` data record. ${s.description || ""}`.trim(),
      parameters: s.parameters
    }
  }));
}

export function specsToTools(tools) {
  return tools.map((t) => ({
    type: "function",
    function: { name: t.name, description: t.description || "", parameters: t.parameters }
  }));
}

export function buildDeveloperPrompt(mode, date = new Date()) {
  const pad = (n) => String(n).padStart(2, "0");
  const iso = `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}T${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`;
  const weekday = date.toLocaleDateString("en-US", { weekday: "long" });
  const desc =
    mode === "stud"
      ? "Mode: STUD (Speech to Useful Data). Extract zero or more typed data records using the extract_* functions; emit no call if the utterance contains no useful structured data."
      : "Mode: STUA (Speech to Useful Actions). Emit zero or more tool calls for actionable requests; emit no call if no action is requested.";
  return `Current date and time given in YYYY-MM-DDTHH:MM:SS format: ${iso}\nDay of week is ${weekday}\n${desc}\nYou are a model that can do function calling with the following functions`;
}

class FGParser {
  constructor(s) { this.s = s; this.i = 0; }
  ws() { while (this.i < this.s.length && /\s/.test(this.s[this.i])) this.i++; }
  val() {
    this.ws();
    if (this.s.startsWith(ESC, this.i)) return this.esc();
    const ch = this.s[this.i];
    if (ch === "{") return this.obj();
    if (ch === "[") return this.arr();
    if (ch === '"' || ch === "'") return this.quoted(ch);
    return this.prim();
  }
  esc() {
    this.i += ESC.length;
    const end = this.s.indexOf(ESC, this.i);
    if (end === -1) throw new Error("Unterminated <escape>");
    const v = this.s.slice(this.i, end);
    this.i = end + ESC.length;
    return v;
  }
  quoted(q) {
    this.i++;
    let out = "";
    while (this.i < this.s.length) {
      const ch = this.s[this.i];
      if (ch === "\\" && this.i + 1 < this.s.length) { out += this.s[this.i + 1]; this.i += 2; }
      else if (ch === q) { this.i++; return out; }
      else { out += ch; this.i++; }
    }
    throw new Error("Unterminated string");
  }
  arr() {
    this.i++;
    const items = [];
    this.ws();
    if (this.s[this.i] === "]") { this.i++; return items; }
    while (this.i < this.s.length) {
      items.push(this.val());
      this.ws();
      if (this.s[this.i] === ",") { this.i++; continue; }
      if (this.s[this.i] === "]") { this.i++; return items; }
      throw new Error("Bad array");
    }
    throw new Error("Unterminated array");
  }
  obj() {
    this.ws();
    if (this.s[this.i] !== "{") throw new Error("Expected {");
    this.i++;
    const out = {};
    this.ws();
    if (this.s[this.i] === "}") { this.i++; return out; }
    while (this.i < this.s.length) {
      this.ws();
      let key = "";
      if (this.s.startsWith(ESC, this.i)) key = this.esc();
      else if (this.s[this.i] === '"' || this.s[this.i] === "'") key = this.quoted(this.s[this.i]);
      else {
        const start = this.i;
        while (this.i < this.s.length && !/[:,}\s]/.test(this.s[this.i])) this.i++;
        key = this.s.slice(start, this.i);
      }
      this.ws();
      if (this.s[this.i] !== ":") throw new Error("Expected :");
      this.i++;
      out[key] = this.val();
      this.ws();
      if (this.s[this.i] === ",") { this.i++; continue; }
      if (this.s[this.i] === "}") { this.i++; return out; }
      throw new Error("Bad object");
    }
    throw new Error("Unterminated object");
  }
  prim() {
    const start = this.i;
    while (this.i < this.s.length && !/[,}\]\s]/.test(this.s[this.i])) this.i++;
    const raw = this.s.slice(start, this.i);
    if (raw === "true") return true;
    if (raw === "false") return false;
    if (raw === "null") return null;
    const num = Number(raw);
    return Number.isFinite(num) && raw !== "" ? num : raw;
  }
}

export function parseFunctionCalls(text) {
  const calls = [];
  let pos = 0;
  while (true) {
    const idx = text.indexOf("call:", pos);
    if (idx === -1) break;
    let j = idx + 5;
    while (j < text.length && /[A-Za-z0-9_]/.test(text[j])) j++;
    const name = text.slice(idx + 5, j);
    while (j < text.length && /\s/.test(text[j])) j++;
    if (!name || text[j] !== "{") { pos = j + 1; continue; }
    try {
      const p = new FGParser(text.slice(j));
      const args = p.obj();
      calls.push({ name, arguments: args });
      pos = j + p.i;
    } catch {
      pos = j + 1;
    }
  }
  return calls;
}
