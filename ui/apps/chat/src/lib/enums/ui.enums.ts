export { ColorMode, MouseButton, PointerType, TooltipSide } from '@ggml-org/llama-ui/enums';

export enum ScrollCarouselVariant {
	CENTER = 'center',
	TOP = 'top'
}

export enum SidebarAction {
	MANAGE_MODELS = 'manage-models',
	MCP_SERVERS = 'mcp-servers',
	NEW_CHAT = 'new-chat',
	SEARCH = 'search',
	SETTINGS = 'settings'
}

export enum UrlProtocol {
	DATA = 'data:',
	FILE = 'file:',
	HTTP = 'http:',
	HTTPS = 'https:',
	WEBSOCKET = 'ws:',
	WEBSOCKET_SECURE = 'wss:'
}

export enum MenuKind {
	CONTEXT = 'context',
	DROPDOWN = 'dropdown'
}
