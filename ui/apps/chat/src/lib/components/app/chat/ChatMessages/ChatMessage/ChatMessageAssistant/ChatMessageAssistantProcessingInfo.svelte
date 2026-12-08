<script lang="ts">

	interface Props {
		text: string;
	}

	let { text }: Props = $props();
</script>

<div class="py-1.5 text-body-sm">
	<span class="shimmer-text font-medium">{text}</span>
</div>
