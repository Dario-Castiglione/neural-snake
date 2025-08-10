<template>
  <div class="min-h-screen bg-neutral-900 text-white">
    <div class="max-w-3xl mx-auto py-8">
      <h1 class="text-2xl font-semibold mb-4">Snake Brain</h1>
      <SnakeBoard />
    </div>
  </div>
</template>

<script setup lang="ts">
  import SnakeBoard from "../../components/SnakeBoard.vue"
</script>
