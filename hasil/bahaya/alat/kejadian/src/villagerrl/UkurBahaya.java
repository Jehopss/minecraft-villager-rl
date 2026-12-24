package villagerrl;

import java.io.IOException;
import java.io.PrintWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;

import net.fabricmc.api.ModInitializer;
import net.fabricmc.fabric.api.entity.event.v1.ServerLivingEntityEvents;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerTickEvents;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Registry;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.gametest.framework.GameTestHelper;
import net.minecraft.resources.Identifier;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.damagesource.DamageSource;
import net.minecraft.world.effect.MobEffectInstance;
import net.minecraft.world.effect.MobEffects;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EntitySpawnReason;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.entity.ai.memory.MemoryModuleType;
import net.minecraft.world.entity.animal.golem.IronGolem;
import net.minecraft.world.entity.monster.Enemy;
import net.minecraft.world.entity.monster.PatrollingMonster;
import net.minecraft.world.entity.monster.zombie.Zombie;
import net.minecraft.world.entity.npc.villager.Villager;
import net.minecraft.world.entity.projectile.Projectile;
import net.minecraft.world.entity.raid.Raid;
import net.minecraft.world.entity.schedule.Activity;
import net.minecraft.world.level.levelgen.Heightmap;
import net.minecraft.world.phys.Vec3;

/**
 * Satu desa, satu kebijakan, satu kejadian bahaya. Desanya buatan game sendiri (lima jenis, dunia datar, tanpa monster lain).
 *
 * Tiap kejadian diulang 4 kali dengan kebijakan yang digeser, jadi tiap desa mengalami bahaya yang sama dengan keempat kebijakan:
 *   kerja  = kerja terus, nggak peduli bahaya (reaksi panik bawaan game tetap jalan)
 *   dekat  = sembunyi kalau villager itu sendiri melihat musuh dekat atau ada raid, selain itu kerja (aturan if-else)
 *   alarm  = sembunyi selama bahayanya masih ada di sekitar desa, selain itu kerja
 *   rumah  = sembunyi terus, sudah di rumah sebelum bahayanya datang
 * Jam pertama tiap kejadian masih aman. Bahayanya datang sekali di tengah jam kedua. Health nggak dipulihkan, yang mati
 * disingkirkan sampai kejadian berikutnya.
 *
 * -Dbahaya.fase=nama:jumlah:jam mulai:lama;...   mis. patroli:5:2:8;raid:0:2:9
 */
public class UkurBahaya implements ModInitializer {
  static final long SEED = Long.getLong("bahaya.seed", 1);
  static final int DESA = Integer.getInteger("bahaya.desa", 10), JARAK = 512;
  static final int TEPI = 120;   // area yang disimulasikan (batas forceload 256 chunk). Yang keluar dari sini jadi beku, jadi harus lega
  static final String[] JENIS = {"plains", "desert", "savanna", "snowy", "taiga"}, KEBIJAKAN = {"kerja", "dekat", "alarm", "rumah"};
  static final Map<String, EntityType<? extends Mob>> MOB = Map.of("zombi", EntityType.ZOMBIE, "husk", EntityType.HUSK, "kepung", EntityType.ZOMBIE,
      "patroli", EntityType.PILLAGER, "zoglin", EntityType.ZOGLIN, "warden", EntityType.WARDEN, "wither", EntityType.WITHER, "drowned", EntityType.DROWNED);

  record Fase(String nama, int jumlah, int mulai, int lama, int putar) {}

  static class Catatan {
    int id, desa, jam = -1, musuh, raid, aksi, tick, kerja, dekat, panik, terancam, jml, beku, umur;
    float health, luka;
    String oleh = "", mati = "";
    boolean pekerja, selesai = true, tewas, gugur;
    Vec3 tempat;
  }

  final List<Fase> fase = new ArrayList<>();
  final Map<Villager, Catatan> semua = new LinkedHashMap<>();
  final Map<Villager, Boolean> pilihan = new LinkedHashMap<>();
  final List<BlockPos> desa = new ArrayList<>();
  final List<List<Mob>> rombongan = new ArrayList<>();
  final List<ServerPlayer> pemain = new ArrayList<>();
  final Raid[] raid = new Raid[DESA];
  final Random acak = new Random(SEED);
  PrintWriter hasil;
  int f = -1, jamLalu = -1, sisa;
  boolean jalan;
  long mulai;

  @Override
  public void onInitialize() {
    String[] daftar = System.getProperty("bahaya.fase").split(";");
    for (boolean akhir : new boolean[] {false, true}) {   // wither menghancurkan bangunan, jadi semuanya di akhir
      for (int r = 0; r < KEBIJAKAN.length; r++) {
        for (String x : daftar) {
          String[] y = x.split(":");
          if (y[0].equals("wither") == akhir) fase.add(new Fase(y[0], Integer.parseInt(y[1]), Integer.parseInt(y[2]), Integer.parseInt(y[3]), r));
        }
      }
    }
    Registry.register(BuiltInRegistries.TEST_FUNCTION, Identifier.fromNamespaceAndPath("villagerrl-bahaya", "bahaya"), this::ukur);
    ServerLivingEntityEvents.AFTER_DAMAGE.register((e, sumber, awal, kena, blok) -> luka(e, sumber, kena, false));
    ServerLivingEntityEvents.ALLOW_DEATH.register((e, sumber, besar) -> {
      if (!(e instanceof Villager v) || !semua.containsKey(v)) return true;
      luka(v, sumber, besar, true);
      if (sumber.getEntity() instanceof Zombie && acak.nextBoolean()) {   // kesulitan Normal: 50% korban zombi berubah jadi zombi
        Mob z = EntityType.ZOMBIE_VILLAGER.spawn((ServerLevel) v.level(), v.blockPosition(), EntitySpawnReason.CONVERSION);
        if (z != null) {
          z.setPersistenceRequired();
          rombongan.get(semua.get(v).desa).add(z);
        }
      }
      singkirkan(v, true);
      return false;
    });
    ServerTickEvents.END_SERVER_TICK.register(s -> {
      if (jalan) tick(s.overworld());
    });
  }

  void luka(Entity e, DamageSource s, float besar, boolean mati) {
    Catatan c = semua.get(e);
    if (c == null || c.tewas || besar <= 0) return;
    c.luka += besar;
    c.oleh = s.getEntity() == null ? s.getMsgId() : EntityType.getKey(s.getEntity().getType()).getPath();
    if (mati) {
      c.mati = c.oleh;
      c.tewas = true;
    }
  }

  /** Dipindah ke langit dan dibekukan, jadi nggak bisa jadi sasaran lagi. Kasur dan tempat kerjanya tetap miliknya. */
  void singkirkan(Villager v, boolean ya) {
    Catatan c = semua.get(v);
    v.setHealth(v.getMaxHealth());
    v.clearFire();
    v.removeAllEffects();
    if (c.gugur == ya) return;
    c.gugur = ya;
    if (v.isSleeping()) v.stopSleeping();
    if (ya) c.tempat = v.position();
    v.setInvulnerable(ya);
    v.setNoAi(ya);
    v.setDeltaMovement(Vec3.ZERO);
    v.teleportTo(c.tempat.x, ya ? 250 : c.tempat.y, c.tempat.z);
  }

  String kebijakan(int i) {
    return KEBIJAKAN[(i + fase.get(f).putar) % KEBIJAKAN.length];
  }

  boolean bahaya(int i) {
    return raid[i] != null && raid[i].isActive() || rombongan.get(i).stream().anyMatch(m -> m.isAlive() && m.blockPosition().closerThan(desa.get(i), 64));
  }

  void ukur(GameTestHelper test) {
    ServerLevel level = test.getLevel();
    mulai = System.currentTimeMillis();
    try {
      hasil = new PrintWriter(Files.newBufferedWriter(Path.of(System.getProperty("bahaya.out"))));
    } catch (IOException e) {
      throw new IllegalStateException(e);
    }
    hasil.println("mode,seed,desa,villager,hari,jam,musuh,health,raid,aksi,tick,kerja,dekat,panik,terancam,luka,oleh,health_akhir,musuh_akhir,mati,bahaya,jml,jml_akhir,beku");
    VillagerRL.decide = (v, obs) -> {
      Catatan c = semua.get(v);
      boolean kerja = c == null || f < 0 || f >= fase.size() || switch (kebijakan(c.desa)) {
        case "kerja" -> true;
        case "dekat" -> obs[1] == 0 && obs[3] == 0;
        case "alarm" -> !bahaya(c.desa);
        default -> false;
      };
      pilihan.put(v, kerja);
      return kerja;
    };
    for (String g : List.of("spawn_mobs false", "advance_time false", "advance_weather false", "random_tick_speed 0", "villagerrl:enabled false")) cmd(level, "gamerule " + g);
    for (String c : List.of("weather clear", "difficulty normal", "time set 3000")) cmd(level, c);
    level.getServer().getPlayerList().setViewDistance(4);
    level.getServer().getPlayerList().setSimulationDistance(4);
    for (int i = 0; i < DESA; i++) {
      BlockPos p = new BlockPos(4000 + (int) SEED * 4096 + i % 5 * JARAK, -60, 4000 + i / 5 * JARAK);
      desa.add(p);
      rombongan.add(new ArrayList<>());
      cmd(level, "forceload add %d %d %d %d".formatted(p.getX() - TEPI, p.getZ() - TEPI, p.getX() + TEPI, p.getZ() + TEPI));
    }
    test.startSequence().thenIdle(100).thenExecute(() -> {
      for (int i = 0; i < DESA; i++) {
        cmd(level, "place structure minecraft:village_%s %d -60 %d".formatted(JENIS[i % 5], desa.get(i).getX(), desa.get(i).getZ()));
      }
    }).thenIdle(4000).thenExecute(() -> {
      cmd(level, "kill @e[type=!villager,type=!iron_golem,type=!player,distance=0..]");   // ternak dan kucing cuma bikin lambat
      for (int i = 0; i < DESA; i++) {
        BlockPos p = desa.get(i);
        int n = 0, lain = 0;
        for (Villager v : level.getEntities(EntityType.VILLAGER, v -> v.blockPosition().closerThan(p, 140))) {
          Catatan c = new Catatan();
          c.id = semua.size();
          c.desa = i;
          c.pekerja = !v.isBaby() && v.getBrain().hasMemoryValue(MemoryModuleType.JOB_SITE);
          semua.put(v, c);
          if (c.pekerja) n++; else lain++;
        }
        ServerPlayer o = test.makeMockServerPlayerInLevel();
        o.getAbilities().flying = true;
        o.setNoGravity(true);
        o.teleportTo(p.getX() + 8, -20, p.getZ() + 8);
        level.getChunkSource().move(o);
        pemain.add(o);
        System.out.printf("[bahaya] desa %d %s: %d villager punya kerjaan, %d nggak%n", i, JENIS[i % 5], n, lain);
      }
      cmd(level, "gamerule villagerrl:enabled true");
      cmd(level, "gamerule advance_time true");
      jalan = true;
    }).thenWaitUntil(() -> test.assertTrue(f >= fase.size(), "belum selesai")).thenSucceed();
  }

  void tick(ServerLevel level) {
    int jam = VillagerRL.hour(level);
    if (jam != jamLalu) {
      tutup();
      if (sisa == 0) {
        if (!ganti(level)) return;
        jamLalu = -1;   // jam pertama tiap fase dicatat mulai tick berikutnya, setelah villager memutuskan
        return;
      }
      jamLalu = jam;
      sisa--;
      for (var x : semua.entrySet()) {
        Villager v = x.getKey();
        Catatan c = x.getValue();
        if (v.isRemoved() || c.gugur) continue;
        float[] obs = VillagerRL.observe(level, v);
        c.jam = jam;
        c.musuh = (int) obs[1];
        c.health = v.getHealth();
        c.raid = (int) obs[3];
        c.aksi = pilihan.getOrDefault(v, true) ? 0 : 1;
        c.jml = hidup(c.desa);
        c.tick = c.kerja = c.dekat = c.panik = c.terancam = c.beku = 0;
        c.luka = 0;
        c.oleh = c.mati = "";
        c.selesai = c.tewas = false;
      }
    }
    if (sisa == fase.get(f).lama - 2 && level.getDayTime() % 1000 == 500) for (int i = 0; i < DESA; i++) datang(level, i);
    for (var x : semua.entrySet()) {
      Villager v = x.getKey();
      Catatan c = x.getValue();
      if (c.selesai || c.tewas || v.isRemoved()) continue;
      c.tick++;
      if (v.tickCount == c.umur) c.beku++;
      c.umur = v.tickCount;
      if (v.getBrain().isActive(Activity.WORK)) c.kerja++;
      if (v.getBrain().isActive(Activity.PANIC)) c.panik++;
      if (v.getBrain().hasMemoryValue(MemoryModuleType.NEAREST_HOSTILE)) c.terancam++;
      if (v.getBrain().isActive(Activity.WORK) && v.getBrain().getMemory(MemoryModuleType.JOB_SITE)
          .map(g -> g.pos().closerToCenterThan(v.position(), 5)).orElse(false)) c.dekat++;
    }
  }

  /** Bersihkan bahaya yang lama, hidupkan lagi semua villager, lalu mulai kejadian berikutnya. */
  boolean ganti(ServerLevel level) {
    for (int i = 0; i < DESA; i++) {
      if (raid[i] != null) raid[i].stop();
      raid[i] = null;
      rombongan.get(i).clear();
    }
    List<Entity> buang = new ArrayList<>();   // termasuk vex, panah, dan anggota raid
    for (Entity e : level.getAllEntities()) if (e instanceof Enemy || e instanceof Projectile) buang.add(e);
    for (int i = 0; i < DESA; i++) {   // tiap kejadian mulai dengan satu golem sehat
      List<? extends IronGolem> g = golem(level, i);
      if (g.isEmpty()) EntityType.IRON_GOLEM.spawn(level, atas(level, desa.get(i)), EntitySpawnReason.COMMAND);
      else g.get(0).setHealth(g.get(0).getMaxHealth());
      buang.addAll(g.subList(Math.min(1, g.size()), g.size()));
    }
    buang.forEach(Entity::discard);
    if (++f >= fase.size()) {
      jalan = false;
      hasil.close();
      System.out.printf("[bahaya] SELESAI %d detik%n", (System.currentTimeMillis() - mulai) / 1000);
      return false;
    }
    cmd(level, "time set " + fase.get(f).mulai * 1000);
    sisa = fase.get(f).lama;
    semua.forEach((v, c) -> {
      singkirkan(v, false);
      BlockPos p = desa.get(c.desa);
      if (!v.blockPosition().closerThan(p, TEPI - 20)) v.teleportTo(p.getX(), atas(level, p).getY(), p.getZ());   // yang kabur jauh dipulangkan
    });
    System.out.printf("[bahaya] fase %d/%d %s mulai, detik ke-%d%n", f + 1, fase.size(), fase.get(f), (System.currentTimeMillis() - mulai) / 1000);
    return true;
  }

  /** Rombongan datang sekali dari pinggir desa (24-40 blok dari pusat). */
  void datang(ServerLevel level, int i) {
    Fase x = fase.get(f);
    BlockPos pusat = desa.get(i);
    if (x.nama.equals("raid")) {
      ServerPlayer p = pemain.get(i);
      p.addEffect(new MobEffectInstance(MobEffects.RAID_OMEN, 600));
      raid[i] = level.getRaids().createOrExtendRaid(p, atas(level, pusat));
      return;
    }
    List<Mob> r = rombongan.get(i);
    Random arah = new Random(SEED * 1_000_003 + x.nama.hashCode() * 7919L + i);   // arah datangnya sama untuk keempat kebijakan
    double sudut = arah.nextDouble() * 2 * Math.PI, jauh = 24 + arah.nextInt(17);
    BlockPos p = pusat.offset((int) (Math.cos(sudut) * jauh), 0, (int) (Math.sin(sudut) * jauh));
    for (int k = 0; k < x.jumlah; k++) {
      Mob m = MOB.get(x.nama).spawn(level, atas(level, p.offset(acak.nextInt(9) - 4, 0, acak.nextInt(9) - 4)),
          x.nama.equals("patroli") ? EntitySpawnReason.PATROL : EntitySpawnReason.EVENT);
      if (m == null) continue;
      m.setPersistenceRequired();
      if (m instanceof PatrollingMonster o) {
        if (r.isEmpty()) o.setPatrolLeader(true);
        o.setPatrolTarget(pusat);
      }
      r.add(m);
    }
  }

  int hidup(int i) {
    return raid[i] != null ? raid[i].getTotalRaidersAlive() : (int) rombongan.get(i).stream().filter(m -> m.isAlive() && m.blockPosition().closerThan(desa.get(i), 110)).count();
  }

  List<? extends IronGolem> golem(ServerLevel level, int i) {
    return level.getEntities(EntityType.IRON_GOLEM, g -> g.isAlive() && g.blockPosition().closerThan(desa.get(i), 140));
  }

  static BlockPos atas(ServerLevel level, BlockPos p) {
    return level.getHeightmapPos(Heightmap.Types.MOTION_BLOCKING_NO_LEAVES, p);
  }

  void tutup() {
    for (var x : semua.entrySet()) {
      Villager v = x.getKey();
      Catatan c = x.getValue();
      if (c.selesai) continue;
      c.selesai = true;
      if (!c.pekerja) continue;
      boolean hilang = v.isRemoved() && !c.tewas;
      hasil.printf(Locale.ROOT, "%s,%d,%d,%d,%d,%d,%d,%.1f,%d,%d,%d,%d,%d,%d,%d,%.1f,%s,%.1f,%d,%s,%s,%d,%d,%d%n", kebijakan(c.desa), SEED, c.desa, c.id, f, c.jam, c.musuh, c.health,
          c.raid, c.aksi, c.tick, c.kerja, c.dekat, c.panik, c.terancam, c.luka, c.oleh, c.tewas || hilang ? 0 : v.getHealth(),
          v.getBrain().hasMemoryValue(MemoryModuleType.NEAREST_HOSTILE) ? 1 : 0, hilang ? "hilang" : c.mati, fase.get(f).nama, c.jml, hidup(c.desa), c.beku);
    }
    hasil.flush();
  }

  static void cmd(ServerLevel level, String c) {
    level.getServer().getCommands().performPrefixedCommand(level.getServer().createCommandSourceStack(), c);
  }
}
