// Project 2 back end: an MCP server that combines the MongoDB task database with a cloud LLM (Groq).
// The mobile app (front end) is the MCP client. It sends a chat message to the "chat" tool,
// and the cloud LLM decides which CRUD action to run (create, read, update, delete).
import 'dotenv/config';
import express from 'express';
import mongoose from 'mongoose';
import { z } from 'zod';
import { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js';
import { StreamableHTTPServerTransport } from '@modelcontextprotocol/sdk/server/streamableHttp.js';

const PORT = process.env.PORT || 3000; // Render sets PORT automatically
const GROQ_URL = process.env.GROQ_URL || 'https://api.groq.com/openai/v1/chat/completions';
const MODEL = process.env.GROQ_MODEL || 'openai/gpt-oss-20b';

// Same task shape and collection as HW4-HW6
const Task = mongoose.model(
  'Task',
  new mongoose.Schema(
    {
      text: { type: String, required: true, trim: true }, // task description
      done: { type: Boolean, default: false },            // completion status
    },
    { timestamps: true }
  )
);

// ---------- CRUD functions (used by the MCP tools AND by the LLM) ----------
const crud = {
  // READ: all tasks, oldest first
  list_tasks: async () => Task.find().sort({ createdAt: 1 }),

  // CREATE: add a new task
  create_task: async ({ text }) => {
    if (!text || !String(text).trim()) throw new Error('Task text is required');
    return Task.create({ text: String(text).trim() });
  },

  // UPDATE: rename a task and/or mark it done / not done
  update_task: async ({ id, text, done }) => {
    const changes = {};
    if (typeof text === 'string' && text.trim()) changes.text = text.trim();
    if (typeof done === 'boolean') changes.done = done;
    const task = await Task.findByIdAndUpdate(id, changes, { new: true, runValidators: true });
    if (!task) throw new Error('Task not found');
    return task;
  },

  // DELETE: remove a task
  delete_task: async ({ id }) => {
    const task = await Task.findByIdAndDelete(id);
    if (!task) throw new Error('Task not found');
    return { deleted: id, text: task.text };
  },
};

// The same CRUD functions described for the LLM (OpenAI/Groq function-calling format)
const LLM_TOOLS = [
  {
    type: 'function',
    function: {
      name: 'list_tasks',
      description: 'Read all tasks (id, text, done).',
      parameters: { type: 'object', properties: {} },
    },
  },
  {
    type: 'function',
    function: {
      name: 'create_task',
      description: 'Create a new task.',
      parameters: {
        type: 'object',
        properties: { text: { type: 'string', description: 'The task description' } },
        required: ['text'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'update_task',
      description: 'Update a task: rename it (text) and/or mark it done or not done (done).',
      parameters: {
        type: 'object',
        properties: {
          id: { type: 'string', description: 'The task id from the task list' },
          text: { type: 'string', description: 'New task text (optional)' },
          done: { type: 'boolean', description: 'true = completed, false = not completed (optional)' },
        },
        required: ['id'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'delete_task',
      description: 'Delete a task.',
      parameters: {
        type: 'object',
        properties: { id: { type: 'string', description: 'The task id from the task list' } },
        required: ['id'],
      },
    },
  },
];

// Sends one request to the cloud LLM (Groq)
async function callGroq(messages) {
  const res = await fetch(GROQ_URL, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${process.env.GROQ_API_KEY}`, // free API key from console.groq.com
    },
    body: JSON.stringify({ model: MODEL, messages, tools: LLM_TOOLS, tool_choice: 'auto' }),
  });
  if (!res.ok) throw new Error(`Groq error ${res.status}: ${await res.text()}`);
  const data = await res.json();
  return data.choices[0].message;
}

// CHAT: the LLM reads the message, calls CRUD functions as needed, then replies
async function chatWithLlm(message) {
  const tasks = await Task.find().sort({ createdAt: 1 });
  const list =
    tasks.map((t) => `- id=${t._id} | ${t.text} | ${t.done ? 'done' : 'not done'}`).join('\n') ||
    '(no tasks yet)';

  const messages = [
    {
      role: 'system',
      content:
        "You manage the user's to-do list with the provided tools. " +
        'Use create_task to add, list_tasks to read, update_task to rename or mark done/not done, ' +
        'and delete_task to remove. Only use task ids from the list below; never make up ids. ' +
        'If the user just asks a general question, answer it without tools. ' +
        `Reply in 1-2 short sentences.\nCurrent tasks:\n${list}`,
    },
    { role: 'user', content: message },
  ];

  const actions = []; // which CRUD actions the LLM performed (shown in the app)
  for (let step = 0; step < 5; step++) {
    const reply = await callGroq(messages);

    // No tool calls means the LLM is done and this is its final answer
    if (!reply.tool_calls || reply.tool_calls.length === 0) {
      return { reply: (reply.content || 'Done.').trim(), actions };
    }

    // Run each CRUD function the LLM asked for and send the results back to it
    messages.push({ role: 'assistant', content: reply.content || '', tool_calls: reply.tool_calls });
    for (const call of reply.tool_calls) {
      let result;
      try {
        const args = JSON.parse(call.function.arguments || '{}');
        const fn = crud[call.function.name];
        if (!fn) throw new Error(`Unknown tool ${call.function.name}`);
        result = await fn(args);
        actions.push(call.function.name);
      } catch (err) {
        result = { error: err.message }; // let the LLM see the error and explain it
      }
      messages.push({ role: 'tool', tool_call_id: call.id, content: JSON.stringify(result) });
    }
  }
  return { reply: 'Done.', actions };
}

// MCP tools return text, so JSON data is sent as a string
const asJson = (data) => ({ content: [{ type: 'text', text: JSON.stringify(data) }] });

// Builds the MCP server and registers its tools
function createServer() {
  const server = new McpServer({ name: 'task-mcp-server', version: '2.0.0' });

  // CHAT: CRUD through LLM interaction (main tool the app uses)
  server.registerTool(
    'chat',
    {
      description: 'Send a message to the cloud LLM, which can create, read, update, and delete tasks',
      inputSchema: { message: z.string().min(1) },
    },
    async ({ message }) => asJson({ model: MODEL, ...(await chatWithLlm(message)) })
  );

  // Direct CRUD tools (the app uses list_tasks to show the list)
  server.registerTool(
    'list_tasks',
    { description: 'Read all tasks', inputSchema: {} },
    async () => asJson(await crud.list_tasks())
  );
  server.registerTool(
    'create_task',
    { description: 'Create a task', inputSchema: { text: z.string().min(1) } },
    async (args) => asJson(await crud.create_task(args))
  );
  server.registerTool(
    'update_task',
    {
      description: 'Rename a task and/or mark it done or not done',
      inputSchema: { id: z.string(), text: z.string().optional(), done: z.boolean().optional() },
    },
    async (args) => asJson(await crud.update_task(args))
  );
  server.registerTool(
    'delete_task',
    { description: 'Delete a task', inputSchema: { id: z.string() } },
    async (args) => asJson(await crud.delete_task(args))
  );

  return server;
}

const app = express();
app.use(express.json());

// Simple check page so you can see the server is awake in a browser
app.get('/', (req, res) => res.send('Task MCP server is running. MCP endpoint: POST /mcp'));

// MCP endpoint (Streamable HTTP, stateless): a fresh MCP server handles each request
app.post('/mcp', async (req, res) => {
  try {
    const server = createServer();
    const transport = new StreamableHTTPServerTransport({
      sessionIdGenerator: undefined, // stateless: no session needed
      enableJsonResponse: true,      // reply with plain JSON
    });
    res.on('close', () => {
      transport.close();
      server.close();
    });
    await server.connect(transport);
    await transport.handleRequest(req, res, req.body);
  } catch (err) {
    console.error(err);
    if (!res.headersSent) {
      res.status(500).json({ jsonrpc: '2.0', error: { code: -32603, message: 'Server error' }, id: null });
    }
  }
});

// Connect to MongoDB Atlas first, then start the server
mongoose
  .connect(process.env.MONGO_URI)
  .then(() => {
    console.log('Connected to MongoDB Atlas');
    app.listen(PORT, () => console.log(`MCP server running on port ${PORT} (POST /mcp)`));
  })
  .catch((err) => console.error('MongoDB connection error:', err.message));
