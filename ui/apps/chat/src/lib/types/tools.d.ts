import type { OpenAIToolDefinition } from './mcp';
import type {
	BackgroundTasksServerEvent,
	BackgroundTaskStatus,
	ToolSource
} from '#lib/enums/index.ts';
import type { Component } from 'svelte';

/**
 * UI metadata for a server or browser tool, keyed by its `BuiltInTool` id.
 */
export interface ToolUiEntry {
	icon: Component;
	label: string;
	source: ToolSource.SERVER | ToolSource.BROWSER;
}

/**
 * A command llama-server keeps running for one conversation after the tool call
 * that started it returned, as its routes answer it (`tools/server/README-dev.md`).
 * The server owns the list; Llama Chat only reads it.
 */
export interface BackgroundTask {
	/** the server's id of the command: the call that started it and the task it became share it */
	id: number;
	command: string;
	/** the model's description of the call, may be empty */
	description: string;
	/** the working directory the command runs in */
	cwd: string;
	/** unix seconds */
	started_at: number;
	status: BackgroundTaskStatus;
}

	| {
			event: BackgroundTasksServerEvent.TASK_EXITED | BackgroundTasksServerEvent.TASK_STARTED;
			task: BackgroundTask;
	  }
	/** a task printed: the offset its output reaches now */
	| { event: BackgroundTasksServerEvent.TASK_OUTPUT; id: number; offset: number };
