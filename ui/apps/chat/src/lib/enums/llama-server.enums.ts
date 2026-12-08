export enum ServerRole {
	/** Single model mode - server running with a specific model loaded */
	MODEL = 'model',
	/** Router mode - server managing multiple model instances */
	ROUTER = 'router'
}

export enum ServerModelStatus {
	DOWNLOAD_FAILED = 'download_failed',
	DOWNLOAD_FINISHED = 'download_finished',
	DOWNLOADED = 'downloaded',
	DOWNLOADING = 'downloading',
	FAILED = 'failed',
	/** A download that never finished: listed by the server without an instance, resumable. */
	INCOMPLETE = 'incomplete',
	LOADED = 'loaded',
	LOADING = 'loading',
	SLEEPING = 'sleeping',
	UNLOADED = 'unloaded'
}

export enum ServerModelSource {
	CACHE = 'cache',
	MODELS_DIR = 'models_dir',
	PRESET = 'preset'
}

export enum ServerModelsSseEventType {
	DOWNLOAD_FAILED = 'download_failed',
	DOWNLOAD_FINISHED = 'download_finished',
	DOWNLOAD_PROGRESS = 'download_progress',
	MODEL_REMOVE = 'model_remove',
	MODEL_STATUS = 'model_status',
	MODELS_RELOAD = 'models_reload',
	STATUS_CHANGE = 'status_change',
	STATUS_UPDATE = 'status_update'
}
