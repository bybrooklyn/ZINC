export enum ToolSource {
	BROWSER = 'browser',
	CUSTOM = 'custom',
	MCP = 'mcp',
	SERVER = 'server'
}

/**
 * Wire-format identifiers for server and browser tools. The string
 * value matches what the model emits in tool call names, so comparing
 * against `BuiltInTool.SERVER_READ_FILE` is equivalent to comparing
 * against the raw `'read_file'` literal - the enum just keeps the two in
 * lock-step and gives TypeScript a single source of truth for autocomplete
 * / rename support.
 *
 * The `SERVER_` / `BROWSER_` prefixes mirror the tool's primary source
 * (llama-server vs llama-ui). `get_info` is the exception: it is served by
 * the server, but llama-ui falls back to a browser implementation when the
 * server does not provide it, so it can surface under both categories in
 * the UI while keeping a single wire name.
 */
export enum BuiltInTool {
	BROWSER_GET_DATETIME = 'get_datetime',
	BROWSER_READ_MEDIA = 'read_media',
	BROWSER_RUN_JAVASCRIPT = 'run_javascript',
	BROWSER_SEARCH_CHATS = 'search_chats',
	SERVER_BACKGROUND_TASK = 'background_task',
	SERVER_EDIT_FILE = 'edit_file',
	SERVER_EXEC_SHELL_COMMAND = 'exec_shell_command',
	SERVER_FILE_GLOB_SEARCH = 'file_glob_search',
	SERVER_GET_INFO = 'get_info',
	SERVER_GREP_SEARCH = 'grep_search',
	SERVER_READ_FILE = 'read_file',
	SERVER_WRITE_FILE = 'write_file'
}

/** What a background task is doing, as llama-server names it */
export enum BackgroundTaskStatus {
	EXITED = 'exited',
	RUNNING = 'running',
	STOPPED = 'stopped'
}

/** The events llama-server sends on `GET /tools/tasks/events` */
export enum BackgroundTasksServerEvent {
	SNAPSHOT = 'snapshot',
	TASK_EXITED = 'task_exited',
	TASK_OUTPUT = 'task_output',
	TASK_STARTED = 'task_started'
}
