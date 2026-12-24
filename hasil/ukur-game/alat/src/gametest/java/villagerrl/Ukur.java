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

import net.fabricmc.api.ModInitializer;
import net.fabricmc.fabric.api.entity.event.v1.ServerLivingEntityEvents;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerTickEvents;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Registry;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.gametest.framework.GameTestHelper;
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
import net.minecraft.world.level.levelgen.Heightmap;
import net.minecraft.world.level.levelgen.WorldOptions;

/**
 * Eksperimen di Minecraft: beberapa hari penuh di desa alami, monster nyala, kesulitan normal, cuaca cerah.
 *
 * Mode: acak (aksi dilempar koin tiap jam, buat menaksir peluang bahaya), vanilla (jadwal bawaan), atau file tabel aksi
 * (baris jam,musuh,health,raid,aksi). Tiap baris hasil = satu villager selama satu jam. Health dipulihkan tiap pagi,
 * karena satu episode di simulasi juga satu hari yang dimulai dengan health penuh.
 */
public class Ukur implements ModInitializer {
  static final long SEED = Long.getLong("ukur.seed", 1);
  static final String MODE = System.getProperty("ukur.mode", "acak");
  static final int DESA = Integer.getInteger("ukur.desa", 4), HARI = Integer.getInteger("ukur.hari", 1);

  static class Catatan {
    int id, desa, hari, rumah = 2, jam = -1, musuh, raid, aksi, tick, kerja, dekat, panik, terancam;
    float health, luka;
    String oleh = "", mati = "";
    boolean selesai;
  }

  final Map<Villager, Catatan> semua = new LinkedHashMap<>();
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
    Registry.register(BuiltInRegistries.TEST_FUNCTION, Identifier.fromNamespaceAndPath("villagerrl-ukur", "ukur"), this::ukur);
    ServerLivingEntityEvents.AFTER_DAMAGE.register((e, sumber, awal, kena, blok) -> luka(e, sumber, kena));
    ServerLivingEntityEvents.AFTER_DEATH.register((e, sumber) -> {
      Catatan c = semua.get(e);
      if (c != null) c.mati = nama(sumber);
    });
    ServerTickEvents.END_SERVER_TICK.register(s -> {
      if (jalan) tick(s.overworld());
    });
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
    List<BlockPos> desa = new ArrayList<>();
    long mulai = System.currentTimeMillis();
    for (int i = 0; desa.size() < DESA && i < 200; i++) {
      BlockPos dekat = new BlockPos((i % 10 - 5) * 1500, 0, (i / 10 + 1) * 1500);
      BlockPos p = level.findNearestMapStructure(StructureTags.VILLAGE, dekat, 40, false);
      if (p != null && desa.stream().allMatch(q -> q.distSqr(p) > 500 * 500)) desa.add(p);
    }
    try {
      hasil = new PrintWriter(Files.newBufferedWriter(Path.of(System.getProperty("ukur.out"))));
    } catch (IOException e) {
      throw new IllegalStateException(e);
    }
    hasil.println("mode,seed,desa,villager,hari,jam,musuh,health,raid,aksi,tick,kerja,dekat,panik,terancam,luka,oleh,health_akhir,musuh_akhir,mati");
    pilihPolicy();
    cmd(level, "gamerule spawn_mobs false");
    cmd(level, "gamerule advance_time false");
    cmd(level, "gamerule advance_weather false");
    cmd(level, "weather clear");
    cmd(level, "difficulty normal");
    cmd(level, "gamerule villagerrl:enabled false");
    cmd(level, "time set 3000");
    level.getServer().getPlayerList().setViewDistance(8);
    level.getServer().getPlayerList().setSimulationDistance(8);
    for (BlockPos p : desa) {
      cmd(level, "forceload add %d %d %d %d".formatted(p.getX() - 88, p.getZ() - 88, p.getX() + 104, p.getZ() + 104));
    }
    System.out.printf("[ukur] seed %d mode %s: %d desa %s, siap %d ms%n", SEED, MODE, desa.size(), desa, System.currentTimeMillis() - mulai);
    test.startSequence().thenIdle(6000).thenExecute(() -> {
      cmd(level, "kill @e[type=!villager,type=!iron_golem,type=!cat,type=!player,distance=0..]");
      for (int i = 0; i < desa.size(); i++) {
        BlockPos p = desa.get(i);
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
        System.out.printf("[ukur] desa %d: %d villager punya kerjaan%n", i, n);
      }
      cmd(level, "gamerule villagerrl:enabled " + !MODE.equals("vanilla"));
      cmd(level, "gamerule spawn_mobs true");
      cmd(level, "gamerule advance_time true");
      cmd(level, "time set 0");
      jalan = true;
    }).thenIdle(24_000 * HARI).thenExecute(() -> {
      tutup(level);
      jalan = false;
      hasil.close();
      System.out.printf("[ukur] SELESAI %d villager, %d mati, %d detik%n", semua.size(), semua.keySet().stream().filter(v -> !v.isAlive()).count(),
          (System.currentTimeMillis() - mulai) / 1000);
    }).thenSucceed();
  }

  void pilihPolicy() {
    if (MODE.equals("vanilla")) return;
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
        tabel.put(x[0] + "," + x[1] + "," + x[2] + "," + x[3], x[4].equals("0"));
      }
    } catch (IOException e) {
      throw new IllegalStateException(e);
    }
    VillagerRL.decide = (v, obs) -> {
      // kolom health di tabel: 1.0/0.5 (policy lama) atau tingkat 1-7 (skenario terukur: kolom raid diisi jam di rumah)
      String awal = Math.round(obs[0] * 24) + "," + (int) obs[1] + ",";
      Boolean lama = tabel.get(awal + obs[2] + "," + (int) obs[3]);
      boolean kerja = lama != null ? lama : tabel.get(awal + (int) Math.ceil(v.getHealth() / 3) + "," + rumah(semua.get(v), Math.round(obs[0] * 24)));
      pilihan.put(v, kerja);
      return kerja;
    };
  }

  /** Sudah berapa jam berturut-turut HIDE sebelum jam ini (0, 1, 2+). Catatannya masih berisi jam lalu sampai tick() jalan. */
  static int rumah(Catatan c, int jam) {
    if (c == null || c.jam < 0) return 2;
    return c.jam == jam ? c.rumah : c.aksi == 0 ? 0 : Math.min(c.rumah + 1, 2);
  }

  long hariBaru(Villager v) {
    return v.level().getDayTime() / 24000;
  }

  void tick(ServerLevel level) {
    if (level.getDayTime() % 24000 == 23999) {   // pagi berikutnya mulai dengan health penuh, sebelum keputusan jam 0
      tutup(level);
      semua.keySet().forEach(v -> { if (v.isAlive()) v.setHealth(v.getMaxHealth()); });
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
        if (!v.isAlive()) continue;
        hidup++;
        float[] obs = VillagerRL.observe(level, v);
        c.hari = hari;
        c.rumah = rumah(c, jam);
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
      System.out.printf("[ukur] hari %d jam %d: %d hidup, %d monster%n", hari, jam, hidup, monster);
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
    hasil.printf(java.util.Locale.ROOT, "%s,%d,%d,%d,%d,%d,%d,%.1f,%d,%d,%d,%d,%d,%d,%d,%.1f,%s,%.1f,%d,%s%n", mode, SEED, c.desa, c.id, c.hari, c.jam, c.musuh, c.health,
        c.raid, c.aksi, c.tick, c.kerja, c.dekat, c.panik, c.terancam, c.luka, c.oleh, v.isAlive() ? v.getHealth() : 0,
        v.getBrain().hasMemoryValue(MemoryModuleType.NEAREST_HOSTILE) ? 1 : 0, v.isAlive() ? "" : c.mati.isEmpty() ? "hilang" : c.mati);
  }

  static void cmd(ServerLevel level, String c) {
    level.getServer().getCommands().performPrefixedCommand(level.getServer().createCommandSourceStack(), c);
  }
}
