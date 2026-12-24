package villagerrl;

import java.io.IOException;
import java.io.PrintWriter;
import java.lang.reflect.Field;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import it.unimi.dsi.fastutil.longs.LongArrayFIFOQueue;
import it.unimi.dsi.fastutil.longs.LongOpenHashSet;

import net.fabricmc.api.ModInitializer;
import net.fabricmc.fabric.api.entity.event.v1.ServerLivingEntityEvents;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerTickEvents;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.core.Registry;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.gametest.framework.GameTestHelper;
import net.minecraft.gametest.framework.GameTestSequence;
import net.minecraft.gametest.framework.GameTestServer;
import net.minecraft.resources.Identifier;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.tags.StructureTags;
import net.minecraft.world.damagesource.DamageSource;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.ai.memory.MemoryModuleType;
import net.minecraft.world.entity.monster.Enemy;
import net.minecraft.world.entity.npc.villager.Villager;
import net.minecraft.world.entity.schedule.Activity;
import net.minecraft.world.level.LightLayer;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.Heightmap;
import net.minecraft.world.level.levelgen.WorldOptions;

/**
 * Salinan Ukur.java (hasil/ukur-game/alat) dengan dua tambahan, buat bahaya yang butuh medan alami:
 *   -Dukur.pilih=gua|tebing|biasa:N   dari N desa alami, ambil yang mulut guanya / tebingnya paling banyak, atau yang paling sedikit guanya
 *   -Dukur.cuaca=thunder              badai petir terus
 *   -Dukur.mode=blok                  satu desa satu kebijakan: sehari kerja terus, besoknya sembunyi terus (atau sebaliknya).
 *                                     Yang mati disingkirkan sampai besoknya, jadi kedua hari dimulai dengan villager yang sama.
 * ukur.jam=13 cuma mengukur siangnya. ukur.hari=0 cuma menghitung skor desanya. Kolom CSV sama dengan Ukur.java, ditambah bahaya, mulut, tebing.
 */
public class UkurAlam implements ModInitializer {
  static final long SEED = Long.getLong("ukur.seed", 1);
  static final String MODE = System.getProperty("ukur.mode", "acak");
  static final int DESA = Integer.getInteger("ukur.desa", 4), HARI = Integer.getInteger("ukur.hari", 1);
  static final int JAM = Integer.getInteger("ukur.jam", 24);   // panjang satu hari ukur, mis. 13 = siangnya saja
  static final String[] PILIH = System.getProperty("ukur.pilih", "acak:" + DESA).split(":");
  static final String CUACA = System.getProperty("ukur.cuaca", "clear");
  static final String BAHAYA = System.getProperty("ukur.bahaya", PILIH[0].equals("acak") ? CUACA.equals("clear") ? "malam" : "badai" : PILIH[0]);

  record Desa(BlockPos pos, int mulut, int tebing) {}

  static class Catatan {
    int id, desa, hari, jam = -1, musuh, raid, aksi, tick, kerja, dekat, panik, terancam;
    float health, luka;
    String oleh = "", mati = "";
    boolean selesai, gugur;
    net.minecraft.world.phys.Vec3 tempat;
  }

  final Map<Villager, Catatan> semua = new LinkedHashMap<>();
  final List<Desa> desa = new ArrayList<>();
  final Map<Villager, Boolean> pilihan = new LinkedHashMap<>();
  PrintWriter hasil;
  int hari = -1, jamLalu = -1;
  boolean jalan;

  @Override
  public void onInitialize() {
    try {   // server tes selalu memakai seed 0 tanpa struktur; diganti biar dunianya beda-beda dan desanya alami
      Field u = Class.forName("sun.misc.Unsafe").getDeclaredField("theUnsafe");
      u.setAccessible(true);
      sun.misc.Unsafe unsafe = (sun.misc.Unsafe) u.get(null);
      for (Field f : GameTestServer.class.getDeclaredFields()) {
        if (f.getType() == WorldOptions.class) {
          Object lama = unsafe.getObject(unsafe.staticFieldBase(f), unsafe.staticFieldOffset(f));
          unsafe.ensureClassInitialized(GameTestServer.class);
          unsafe.putObject(unsafe.staticFieldBase(f), unsafe.staticFieldOffset(f), new WorldOptions(SEED, true, false));
        }
      }
    } catch (ReflectiveOperationException e) {
      throw new IllegalStateException(e);
    }
    Registry.register(BuiltInRegistries.TEST_FUNCTION, Identifier.fromNamespaceAndPath("villagerrl-alam", "alam"), this::ukur);
    ServerLivingEntityEvents.AFTER_DAMAGE.register((e, sumber, awal, kena, blok) -> luka(e, sumber, kena));
    ServerLivingEntityEvents.AFTER_DEATH.register((e, sumber) -> {
      Catatan c = semua.get(e);
      if (c != null) c.mati = nama(sumber);
      else if (e instanceof Villager v) System.out.printf("[lain] villager tanpa catatan mati: %s di %s, waktu %d%n", nama(sumber), v.blockPosition(), v.level().getGameTime());
    });
    if (MODE.equals("blok")) ServerLivingEntityEvents.ALLOW_DEATH.register((e, sumber, besar) -> {
      Catatan c = semua.get(e);
      if (c == null) return true;
      Villager v = (Villager) e;
      c.luka += besar;
      c.oleh = c.mati = nama(sumber);
      c.gugur = true;
      if (!c.selesai) tulis(v, c);
      c.tempat = v.position();
      singkirkan(v, true);
      return false;
    });
    ServerTickEvents.END_SERVER_TICK.register(s -> {
      if (jalan) tick(s.overworld());
    });
  }

  /** Dipindah ke langit dan dibekukan, jadi nggak bisa jadi sasaran lagi. Kasur dan tempat kerjanya tetap miliknya. */
  void singkirkan(Villager v, boolean ya) {
    Catatan c = semua.get(v);
    if (v.isSleeping()) v.stopSleeping();
    v.setHealth(v.getMaxHealth());
    v.clearFire();
    v.removeAllEffects();
    v.setInvulnerable(ya);
    v.setNoAi(ya);
    v.setDeltaMovement(net.minecraft.world.phys.Vec3.ZERO);
    v.teleportTo(c.tempat.x, ya ? 310 : c.tempat.y, c.tempat.z);
  }

  void luka(Object e, DamageSource sumber, float kena) {
    Catatan c = semua.get(e);
    if (c != null) {
      c.luka += kena;
      c.oleh = nama(sumber);
    }
  }

  static String nama(DamageSource s) {
    return s.getEntity() == null ? s.getMsgId() : EntityType.getKey(s.getEntity().getType()).getPath();
  }

  void ukur(GameTestHelper test) {
    ServerLevel level = test.getLevel();
    List<BlockPos> calon = new ArrayList<>();
    int perlu = Integer.parseInt(PILIH[1]);
    long mulai = System.currentTimeMillis();
    for (String t : System.getProperty("ukur.titik", "").split(";")) {   // x,z;x,z = desa tertentu, hasil hitungan skor sebelumnya
      if (!t.isEmpty()) calon.add(new BlockPos(Integer.parseInt(t.split(",")[0]), 0, Integer.parseInt(t.split(",")[1])));
    }
    if (!calon.isEmpty()) perlu = 0;
    for (int i = 0; calon.size() < perlu && i < 400; i++) {
      BlockPos dekat = new BlockPos((i % 10 - 5) * 1500, 0, (i / 10 + 1) * 1500);
      BlockPos p = level.findNearestMapStructure(StructureTags.VILLAGE, dekat, 40, false);
      if (p != null && calon.stream().allMatch(q -> q.distSqr(p) > 500 * 500)) calon.add(p);
    }
    try {
      hasil = new PrintWriter(Files.newBufferedWriter(Path.of(System.getProperty("ukur.out"))));
    } catch (IOException e) {
      throw new IllegalStateException(e);
    }
    hasil.println("mode,seed,desa,villager,hari,jam,musuh,health,raid,aksi,tick,kerja,dekat,panik,terancam,luka,oleh,health_akhir,musuh_akhir,mati,bahaya,mulut,tebing");
    pilihPolicy();
    cmd(level, "gamerule spawn_mobs false");
    cmd(level, "gamerule advance_time false");
    cmd(level, "gamerule advance_weather false");
    cmd(level, "weather " + CUACA + (CUACA.equals("clear") ? "" : " 1000000"));
    if (!CUACA.equals("clear")) cmd(level, "gamerule fire_spread_radius_around_player -1");   // api cuma menyebar kalau ada pemain, jadi tanpa ini kebakaran akibat petir nggak kehitung
    System.out.println("[alam] api bisa menyebar: " + level.canSpreadFireAround(BlockPos.ZERO));
    cmd(level, "difficulty normal");
    cmd(level, "gamerule villagerrl:enabled false");
    cmd(level, "time set 3000");
    level.getServer().getPlayerList().setViewDistance(8);
    level.getServer().getPlayerList().setSimulationDistance(8);
    System.out.printf("[alam] seed %d mode %s %s: %d calon desa, %d ms%n", SEED, MODE, BAHAYA, calon.size(), System.currentTimeMillis() - mulai);
    GameTestSequence urut = test.startSequence();
    for (BlockPos p : calon) {   // satu desa sekali jalan, biar chunk yang sudah dihitung dibuang dulu dari memori
      urut = urut.thenIdle(10).thenExecute(() -> {
        desa.add(skor(level, p));
        System.out.printf("[skor] %d,%d,%d,%d,%d,%s%n", SEED, p.getX(), p.getZ(), desa.getLast().mulut, desa.getLast().tebing, level.getBiome(p.atY(80)).unwrapKey().get().identifier().getPath());
      });
    }
    urut.thenIdle(20).thenExecute(() -> {
      if (!PILIH[0].equals("acak")) desa.sort(java.util.Comparator.comparingInt(d -> PILIH[0].equals("biasa") ? d.mulut + d.tebing : PILIH[0].equals("gua") ? -d.mulut : -d.tebing));
      while (desa.size() > DESA) desa.removeLast();
      if (HARI == 0) desa.clear();
      for (Desa d : desa) {
        BlockPos p = d.pos;
        cmd(level, "forceload add %d %d %d %d".formatted(p.getX() - 88, p.getZ() - 88, p.getX() + 104, p.getZ() + 104));
      }
      System.out.printf("[alam] dipilih %s, siap %d ms%n", desa, System.currentTimeMillis() - mulai);
    }).thenIdle(HARI == 0 ? 1 : 100).thenExecute(() -> hitung(level, "awal")).thenIdle(HARI == 0 ? 1 : 5900).thenExecute(() -> {
      hitung(level, "menetap");
      cmd(level, "kill @e[type=!villager,type=!iron_golem,type=!cat,type=!player,distance=0..]");
      for (int i = 0; i < desa.size(); i++) {
        BlockPos p = desa.get(i).pos;
        int n = 0;
        for (Villager v : level.getEntities(EntityType.VILLAGER, v -> v.blockPosition().distSqr(p.atY(v.getBlockY())) < 130 * 130)) {
          if (v.isBaby() || !v.getBrain().hasMemoryValue(MemoryModuleType.JOB_SITE)) continue;
          Catatan c = new Catatan();
          c.id = semua.size();
          c.desa = i;
          semua.put(v, c);
          n++;
        }
        ServerPlayer pemain = test.makeMockServerPlayerInLevel();
        pemain.getAbilities().flying = true;
        pemain.setNoGravity(true);
        pemain.teleportTo(p.getX() + 8, level.getHeight(Heightmap.Types.WORLD_SURFACE, p.getX() + 8, p.getZ() + 8) + 30, p.getZ() + 8);
        level.getChunkSource().move(pemain);
        System.out.printf("[alam] desa %d: %d villager punya kerjaan%n", i, n);
      }
      cmd(level, "gamerule villagerrl:enabled " + !MODE.equals("vanilla"));
      cmd(level, "gamerule spawn_mobs true");
      for (Desa x : desa) System.out.println("[alam] api bisa menyebar di desa " + desa.indexOf(x) + ": " + level.canSpreadFireAround(x.pos()) + " (aturan bawaan: " + CUACA.equals("clear") + ")");
      cmd(level, "gamerule advance_time true");
      cmd(level, "time set 0");
      jalan = true;
    }).thenIdle(JAM * 1000 * HARI).thenExecute(() -> {
      tutup(level);
      jalan = false;
      hasil.close();
      System.out.printf("[alam] SELESAI %d villager, %d mati, %d detik%n", semua.size(), semua.keySet().stream().filter(v -> !v.isAlive()).count(),
          (System.currentTimeMillis() - mulai) / 1000);
    }).thenSucceed();
  }

  /** Semua villager di desa itu, termasuk yang nganggur dan anak-anak. Turun sebelum monster dinyalakan = jatuh atau tenggelam. */
  void hitung(ServerLevel level, String kapan) {
    for (int i = 0; i < desa.size(); i++) {
      BlockPos p = desa.get(i).pos;
      System.out.printf("[jumlah] %s desa %d (mulut %d, tebing %d): %d villager%n", kapan, i, desa.get(i).mulut, desa.get(i).tebing,
          level.getEntities(EntityType.VILLAGER, v -> v.blockPosition().distSqr(p.atY(v.getBlockY())) < 130 * 130).size());
    }
  }

  void pilihPolicy() {
    if (MODE.equals("vanilla")) return;
    if (MODE.equals("blok")) {
      VillagerRL.decide = (v, obs) -> {
        Catatan c = semua.get(v);
        boolean kerja = c == null || (c.desa + hariBaru(v) + SEED) % 2 == 0;
        pilihan.put(v, kerja);
        return kerja;
      };
      return;
    }
    if (MODE.equals("acak")) {
      VillagerRL.decide = (v, obs) -> {
        Catatan c = semua.get(v);
        boolean kerja = c == null || new Random(SEED * 1_000_003 + c.id * 7919L + hariBaru(v) * 24L + Math.round(obs[0] * 24)).nextInt(1000) < 500;
        pilihan.put(v, kerja);
        return kerja;
      };
      return;
    }
    Map<String, Boolean> tabel = new LinkedHashMap<>();
    try {
      for (String baris : Files.readAllLines(Path.of(MODE))) {
        String[] x = baris.trim().split(",");
        tabel.put(Integer.parseInt(x[0]) + "," + x[1] + "," + (Float.parseFloat(x[2]) == 1) + "," + x[3], x[4].equals("0"));
      }
    } catch (IOException e) {
      throw new IllegalStateException(e);
    }
    VillagerRL.decide = (v, obs) -> {
      boolean kerja = tabel.get(Math.round(obs[0] * 24) + "," + (int) obs[1] + "," + (obs[2] == 1) + "," + (int) obs[3]);
      pilihan.put(v, kerja);
      return kerja;
    };
  }

  long hariBaru(Villager v) {
    return v.level().getDayTime() / 24000;
  }

  void tick(ServerLevel level) {
    if (level.getDayTime() % 24000 == JAM * 1000 - 1) {   // pagi berikutnya mulai dengan health penuh, sebelum keputusan jam 0
      tutup(level);
      semua.keySet().forEach(v -> { if (v.isAlive()) v.setHealth(v.getMaxHealth()); });
      if (JAM < 24) {   // malamnya dilewati, monsternya dibuang
        List<net.minecraft.world.entity.Entity> buang = new ArrayList<>();
        for (var e : level.getAllEntities()) if (e instanceof Enemy) buang.add(e);
        buang.forEach(net.minecraft.world.entity.Entity::discard);
        semua.forEach((v, c) -> {
          if (c.gugur) singkirkan(v, false);
          c.gugur = false;
        });
        cmd(level, "time add " + (24 - JAM) * 1000);
      }
    }
    int jam = VillagerRL.hour(level);
    if (jam != jamLalu) {
      tutup(level);
      if (jam == 0 || hari < 0) hari++;
      jamLalu = jam;
      int monster = 0;
      for (var e : level.getAllEntities()) if (e instanceof Enemy) monster++;
      int hidup = 0;
      for (var x : semua.entrySet()) {
        Villager v = x.getKey();
        Catatan c = x.getValue();
        if (!v.isAlive() || c.gugur) continue;
        hidup++;
        float[] obs = VillagerRL.observe(level, v);
        c.hari = hari;
        c.jam = jam;
        c.musuh = (int) obs[1];
        c.health = v.getHealth();
        c.raid = (int) obs[3];
        c.aksi = MODE.equals("vanilla") ? (jam >= 2 && jam <= 8 ? 0 : 1) : pilihan.getOrDefault(v, true) ? 0 : 1;
        c.tick = c.kerja = c.dekat = c.panik = c.terancam = 0;
        c.luka = 0;
        c.oleh = c.mati = "";
        c.selesai = false;
      }
      System.out.printf("[alam] hari %d jam %d: %d hidup, %d monster%n", hari, jam, hidup, monster);
    }
    for (var x : semua.entrySet()) {
      Villager v = x.getKey();
      Catatan c = x.getValue();
      if (c.selesai) continue;
      if (!v.isAlive()) {
        tulis(v, c);
        continue;
      }
      c.tick++;
      if (v.getBrain().isActive(Activity.WORK)) c.kerja++;
      if (v.getBrain().isActive(Activity.PANIC)) c.panik++;
      if (v.getBrain().hasMemoryValue(MemoryModuleType.NEAREST_HOSTILE)) c.terancam++;
      if (v.getBrain().isActive(Activity.WORK) && v.getBrain().getMemory(MemoryModuleType.JOB_SITE)
          .map(g -> g.pos().closerToCenterThan(v.position(), 5)).orElse(false)) c.dekat++;
    }
  }

  void tutup(ServerLevel level) {
    for (var x : semua.entrySet()) {
      if (x.getValue().jam >= 0 && !x.getValue().selesai) tulis(x.getKey(), x.getValue());
    }
    hasil.flush();
  }

  void tulis(Villager v, Catatan c) {
    c.selesai = true;
    String mode = MODE.contains(".") ? Path.of(MODE).getFileName().toString().replace(".csv", "") : MODE;
    hasil.printf(java.util.Locale.ROOT, "%s,%d,%d,%d,%d,%d,%d,%.1f,%d,%d,%d,%d,%d,%d,%d,%.1f,%s,%.1f,%d,%s,%s,%d,%d%n", mode, SEED, c.desa, c.id, c.hari, c.jam, c.musuh, c.health,
        c.raid, c.aksi, c.tick, c.kerja, c.dekat, c.panik, c.terancam, c.luka, c.oleh, v.isAlive() && !c.gugur ? v.getHealth() : 0,
        v.getBrain().hasMemoryValue(MemoryModuleType.NEAREST_HOSTILE) ? 1 : 0, v.isAlive() && !c.gugur ? "" : c.mati.isEmpty() ? "hilang" : c.mati, BAHAYA, desa.get(c.desa).mulut, desa.get(c.desa).tebing);
  }

  /**
   * mulut = lantai gelap total (tempat monster bisa muncul siang-siang) yang nyambung lewat udara ke permukaan, sampai 48 blok dari pusat desa.
   * tebing = kolom yang permukaannya 10 blok atau lebih di bawah kolom sebelahnya (ravine, jurang, lubang).
   */
  static Desa skor(ServerLevel level, BlockPos p) {
    int r = 48, x0 = p.getX() + 8 - r, z0 = p.getZ() + 8 - r, w = 2 * r + 1, mulut = 0, tebing = 0;
    int[][] t = new int[w][w];
    LongOpenHashSet lihat = new LongOpenHashSet();
    LongArrayFIFOQueue antre = new LongArrayFIFOQueue();
    for (int x = 0; x < w; x++) {
      for (int z = 0; z < w; z++) {
        t[x][z] = level.getChunk(x0 + x >> 4, z0 + z >> 4).getHeight(Heightmap.Types.MOTION_BLOCKING_NO_LEAVES, x0 + x & 15, z0 + z & 15) + 1;
        long q = BlockPos.asLong(x0 + x, t[x][z], z0 + z);
        lihat.add(q);
        antre.enqueue(q);
      }
    }
    for (int x = 0; x < w; x++) {
      for (int z = 0; z < w; z++) {
        int naik = Math.max(Math.max(x > 0 ? t[x - 1][z] : 0, x < w - 1 ? t[x + 1][z] : 0), Math.max(z > 0 ? t[x][z - 1] : 0, z < w - 1 ? t[x][z + 1] : 0));
        if (naik - t[x][z] >= 10) tebing++;
      }
    }
    int dasar = t[r][r] - 40;
    while (!antre.isEmpty()) {
      BlockPos a = BlockPos.of(antre.dequeueLong());
      for (Direction d : Direction.values()) {
        BlockPos q = a.relative(d);
        int x = q.getX() - x0, z = q.getZ() - z0;
        if (x < 0 || z < 0 || x >= w || z >= w || q.getY() > t[x][z] || q.getY() < dasar || !lihat.add(q.asLong())) continue;
        BlockState b = level.getBlockState(q);
        if (b.blocksMotion() || !b.getFluidState().isEmpty()) continue;
        antre.enqueue(q.asLong());
        if (level.getBrightness(LightLayer.SKY, q) == 0 && level.getBrightness(LightLayer.BLOCK, q) == 0
            && level.getBlockState(q.below()).isFaceSturdy(level, q.below(), Direction.UP)) mulut++;
      }
    }
    return new Desa(p, mulut, tebing);
  }

  static void cmd(ServerLevel level, String c) {
    level.getServer().getCommands().performPrefixedCommand(level.getServer().createCommandSourceStack(), c);
  }
}
